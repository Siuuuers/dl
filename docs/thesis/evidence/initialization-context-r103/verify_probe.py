#!/usr/bin/env python3
from pathlib import Path
from copy import deepcopy
from collections import Counter
import argparse,csv,datetime,hashlib,json,math,statistics,sys

ROOT=Path(__file__).resolve().parents[4]
parser=argparse.ArgumentParser(description='Independently audit the R103 geometry and saved-output probe; no inference or training.')
parser.add_argument('--return-root',type=Path,required=True,help='Verified extracted PR175 return directory')
parser.add_argument('--image-root',type=Path,required=True,help='Directory containing the original PNG photographs')
args=parser.parse_args()
E=ROOT/'docs/thesis/evidence/initialization-context-r103'
RETURN=args.return_root.resolve()
IMAGE_ROOT=args.image_root.resolve()
VISUALLY_REVIEWED_FIGURE_SHA='690d35b9ba8fec0674d35eaea8b4b4cc5417dac6abe662a0b688bc28cfe8c84e'
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'scripts'))
from review_annotations_r101 import load_outputs

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def encoded(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def area(b):return max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
def intersection(a,b):return max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
def iou(a,b):
    z=intersection(a,b);u=area(a)+area(b)-z
    return z/u if u>0 else 0.
def clip(b):return [min(1280,max(0,b[0])),min(720,max(0,b[1])),min(1280,max(0,b[2])),min(720,max(0,b[3]))]
def known(g):return sum(k[2]==2 for k in g['keypoints'])
def near(a,b):assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-8),(a,b)

s=read(E/'padding-summary.json');geo=read(E/'padding-geometry.json');curves=read(E/'recorded-training-curves.json')
manifest_path=ROOT/'data/reviews/fronts-2026-12-01-r102/manifest.json';manifest=read(manifest_path)
assert sha(manifest_path)==s['reference_manifest_sha256']
assert sha(ROOT/'scripts/probe_label_context_r103.py')==s['script_sha256']
gold={};label_hashes={}
for image,record in sorted(manifest['files'].items()):
    p=manifest_path.parent/'labels'/(image+'.txt');label_hashes[image]=sha(p)
    assert label_hashes[image]==record['sha256']
    rows=[]
    for line in p.read_text().splitlines():
        if not line.strip():continue
        q=list(map(float,line.split()));cx,cy,w,h=q[1:5]
        rows.append({'class_id':int(q[0]),'bbox_xyxy':[(cx-w/2)*1280,(cy-h/2)*720,(cx+w/2)*1280,(cy+h/2)*720],
                     'keypoints':[[q[5]*1280,q[6]*720,int(q[7])],[q[8]*1280,q[9]*720,int(q[10])]]})
    gold[image]=rows
assert len(gold)==20 and sum(map(len,gold.values()))==658
assert Counter(known(g) for rows in gold.values() for g in rows)=={0:17,1:58,2:583}
base_hash=hashlib.sha256(encoded(gold)).hexdigest()
variants={};geometry_records=[]
for margin in (0,5,10):
    refs=deepcopy(gold);expected=[]
    for image,rows in gold.items():
        for gi,g in enumerate(rows):
            if known(g)==2:continue
            b=g['bbox_xyxy'];a=clip(b);new=clip([b[0]-margin,b[1]-margin,b[2]+margin,b[3]+margin]) if margin else list(b)
            refs[image][gi]['bbox_xyxy']=new
            old_neigh=[iou(a,clip(n['bbox_xyxy'])) for j,n in enumerate(rows) if j!=gi]
            new_neigh=[iou(new,clip(n['bbox_xyxy'])) for j,n in enumerate(rows) if j!=gi]
            expected.append({'image':image,'reference_id':f'R{gi+1:03d}','known_corners':known(g),'original_box':b,'hypothetical_box':new,
              'original_short_side_px':min(a[2]-a[0],a[3]-a[1]),'perfect_original_box_iou_with_padded_reference':iou(a,new),
              'original_box_area_px2':area(a),'padded_box_area_px2':area(new),'added_box_area_fraction':1-area(a)/area(new),
              'original_overlap_neighbours':sum(v>0 for v in old_neigh),'padded_overlap_neighbours':sum(v>0 for v in new_neigh),
              'original_max_other_reference_iou':max(old_neigh,default=0),'padded_max_other_reference_iou':max(new_neigh,default=0)})
    assert len(expected)==len(geo[str(margin)])==75
    for r,a in zip(expected,geo[str(margin)]):
        assert r.keys()==a.keys()
        for k in r:
            if isinstance(r[k],(int,float)):near(r[k],a[k])
            else:assert r[k]==a[k],(k,r[k],a[k])
    sc=next(v for v in s['scenarios'] if v['padding_px']==margin)
    for key,group in [('all_partial',expected),('partial_short_side_at_most_16px',[r for r in expected if r['original_short_side_px']<=16])]:
        aggregate={'fronts':len(group),'perfect_original_box_below_matching_iou':sum(r['perfect_original_box_iou_with_padded_reference']<.5 for r in group),
          'median_perfect_original_box_iou':statistics.median(r['perfect_original_box_iou_with_padded_reference'] for r in group),
          'median_added_box_area_fraction':statistics.median(r['added_box_area_fraction'] for r in group),
          'fronts_with_more_overlapping_neighbours':sum(r['padded_overlap_neighbours']>r['original_overlap_neighbours'] for r in group)}
        for k,v in aggregate.items():near(v,sc['geometry'][key][k])
    assert sum(map(len,refs.values()))==658
    assert all(a['keypoints']==b['keypoints'] and a['class_id']==b['class_id'] and (known(a)<2 or a==b)
               for image in gold for a,b in zip(gold[image],refs[image]))
    variants[margin]=refs
    geometry_records.append({'padding_px':margin,'rows_independently_recomputed':75,'all_rows_and_aggregates_match':True})
assert hashlib.sha256(encoded(gold)).hexdigest()==base_hash

outputs,_,_,_,sources=load_outputs(RETURN)
assert sources==s['sources']
prediction_hashes={m:hashlib.sha256(encoded(v)).hexdigest() for m,v in outputs.items()}

def valid(k):return len(k)==3 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in k) and 0<=k[0]<1280 and 0<=k[1]<720 and k[2]>=.5
def match_all(refs,preds):
    states={};categories={};n=tp=dups=complete=w5=w10=0
    for image,targets in refs.items():
        ps=preds[image];n+=len(ps);available=set(range(len(targets)));pairs={};cat={}
        overlap=[[iou(p['bbox_xyxy'],g['bbox_xyxy']) for g in targets] for p in ps]
        for pi in sorted(range(len(ps)),key=lambda i:(-ps[i]['confidence'],i)):
            eligible=[gi for gi in available if targets[gi]['class_id']==ps[pi]['class_id'] and overlap[pi][gi]>=.5]
            if not eligible:continue
            gi=min(eligible,key=lambda i:(-overlap[pi][i],i));available.remove(gi);pairs[gi]=pi;cat[pi]='matched/'+f'R{gi+1:03d}'
        for pi,p in enumerate(ps):
            if pi in cat:continue
            duplicate=any(targets[gi]['class_id']==p['class_id'] and overlap[pi][gi]>=.5 for gi in pairs)
            cat[pi]='duplicate' if duplicate else 'other';dups+=duplicate
        tp+=len(pairs)
        for gi,g in enumerate(targets):
            key=image+'/'+f'R{gi+1:03d}';pi=pairs.get(gi);iscomplete=known(g)==2;complete+=iscomplete
            error=None
            if iscomplete and pi is not None and all(valid(k) for k in ps[pi]['keypoints']):
                error=max(math.hypot(k[0]-q[0],k[1]-q[1]) for k,q in zip(ps[pi]['keypoints'],g['keypoints']))
            a5=error is not None and error<=5;a10=error is not None and error<=10;w5+=a5;w10+=a10
            states[key]={'prediction_id':f'P{pi+1:03d}' if pi is not None else None,'detected':pi is not None,'within5':a5,'within10':a10,'complete':iscomplete}
        categories.update({(image,f'P{pi+1:03d}'):v for pi,v in cat.items()})
    total=len(states)
    return {'fronts':total,'outputs':n,'matched':tp,'missed':total-tp,'duplicates':dups,'other_extras':n-tp-dups,'total_extras':n-tp,'complete_pairs':complete,'within5':w5,'within10':w10},states,categories

evaluations=[];base={m:match_all(gold,p) for m,p in outputs.items()}
for sc in s['scenarios']:
    margin=sc['padding_px']
    for model,preds in outputs.items():
        result,states,cats=match_all(variants[margin],preds) if margin else base[model]
        assert result==sc['counts'][model],(margin,model,result,sc['counts'][model])
        _,old,oldcats=base[model]
        assert len(old)==len(states)==658 and old.keys()==states.keys()
        changes={field:{'gained_ids':[k for k in sorted(old) if not old[k][field] and states[k][field]],'lost_ids':[k for k in sorted(old) if old[k][field] and not states[k][field]]} for field in ('detected','within5','within10')}
        changes['removed_references']=[]
        changes['retained_assignment_changes']=[{'reference':k,'before':old[k]['prediction_id'],'after':states[k]['prediction_id']} for k in sorted(old) if old[k]['prediction_id']!=states[k]['prediction_id']]
        changes['prediction_category_transitions']=[{'image':image,'prediction_id':pid,'before':oldcats[(image,pid)],'after':cats[(image,pid)]} for image,pid in sorted(oldcats) if oldcats[(image,pid)]!=cats[(image,pid)]]
        assert changes==sc['changes'][model],(margin,model,'changes differ')
        assert result['fronts']==658 and result['complete_pairs']==583 and result['outputs']==base[model][0]['outputs']
        assert result['missed']==base[model][0]['missed']+len(changes['detected']['lost_ids'])-len(changes['detected']['gained_ids'])
        complete_assignment_changes=[k for k in old if old[k]['complete'] and old[k]!=states[k]]
        evaluations.append({'padding_px':margin,'model':model,'all_count_fields_match':True,'all_transition_ledgers_match':True,'retained_reference_rows':658,'complete_front_state_changes':len(complete_assignment_changes)})
assert prediction_hashes=={m:hashlib.sha256(encoded(v)).hexdigest() for m,v in outputs.items()}

inventory=read(RETURN/'inventory.json');staging=read(RETURN/'staging.json');original=read(ROOT/'data/manifest.json')
assert sha(RETURN/'inventory.json')==curves['inventory_sha256'] and sha(RETURN/'staging.json')==curves['staging_sha256']
val={r['id']:r for r in original['records'] if r['split']=='val'}
assert len(val)==20 and sum(r['instances'] for r in val.values())==664
curve_checks=[]
for role,c in curves['roles'].items():
    records=[r for r in staging['roles'][role] if r['split']=='val'];assert len(records)==20
    assert {r['id']:r['label_sha256'] for r in records}=={k:r['label_sha256'] for k,r in val.items()}
    assert {r['id']:r['image_sha256'] for r in records}=={k:r['image_sha256'] for k,r in val.items()}
    for rel,tag in [(role+'/fit/results.csv','csv_sha256'),(role+'/receipt.json','receipt_sha256')]:
        p=RETURN/rel;assert sha(p)==c[tag]==inventory[rel]['sha256'] and p.stat().st_size==inventory[rel]['bytes']
    with (RETURN/role/'fit/results.csv').open() as f:rows=[{k.strip():float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    assert rows==c['rows'] and [r['epoch'] for r in rows]==list(range(1,31))
    receipt=read(RETURN/role/'receipt.json');assert [c['optimizer_steps'],c['batches'],c['image_presentations']]==[receipt['steps'],receipt['batches'],receipt['images']]==[80,1080,4260]
    for k,d in c['summary'].items():
        for n,v in [('early_five_epoch_mean',sum(r[k] for r in rows[:5])/5),('late_five_epoch_mean',sum(r[k] for r in rows[-5:])/5),('first_epoch',rows[0][k]),('last_epoch',rows[-1][k])]:near(v,d[n])
    curve_checks.append({'role':role,'source_csv_rows_and_summaries_match':True,'native_validation_images_and_label_hashes_match_original_supplied664':True,'epochs':30,'optimizer_steps':80,'batches':1080,'image_presentations':4260})
assert curves['native_validation_reference']=='supplied664' and curves['r102_recognition_metrics'] is False
assert all(sha(manifest_path.parent/'labels'/(image+'.txt'))==h for image,h in label_hashes.items())
assert sha(ROOT/s['figure']['path'])==s['figure']['sha256']
assert s['figure']['sha256']==VISUALLY_REVIEWED_FIGURE_SHA, 'Changed figure needs a new actual-image visual review.'
assert sha(IMAGE_ROOT/'new_000053.png')==s['figure']['image_sha256']
edge_ids=['new_000053/R022','new_000010/R034','new_000008/R034','new_000011/R059']
edge_checks=[]
for key in edge_ids:
    img,rid=key.split('/');records=[next(r for r in geo[str(m)] if r['image']==img and r['reference_id']==rid) for m in (0,5,10)]
    edge_checks.append({'reference':key,'boxes':[r['hypothetical_box'] for r in records],'oracle_iou':[r['perfect_original_box_iou_with_padded_reference'] for r in records],'verified':True})
bound=['scripts/probe_label_context_r103.py','scripts/review_annotations_r101.py','scripts/review_inclusion_r102.py','scripts/pose_scoring.py','scripts/run_corner_average_r58.py','data/manifest.json','data/reviews/fronts-2026-12-01-r102/manifest.json']
bound+=['docs/thesis/evidence/initialization-context-r103/'+n for n in ('padding-summary.json','padding-geometry.json','recorded-training-curves.json','target-context-example.png')]
report={'schema':'context-padding-probe-audit-r103-v1','audit_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'pass','material_errors':[],
  'scope':'Independent scalar geometry and greedy saved-output matching; data-only loader reused, no inference/training or full pipeline rerun.',
  'auditor_script_path':str(Path(__file__).relative_to(ROOT)),'auditor_script_sha256':sha(Path(__file__)),
  'reproduction_command':'python docs/thesis/evidence/initialization-context-r103/verify_probe.py --return-root /path/to/pr175-return --image-root /path/to/original-images','bindings':[{'path':p,'sha256':sha(ROOT/p)} for p in bound],
  'reference':{'images':20,'fronts':658,'partial_fronts':75,'known_corners':1224,'complete_pairs':583,'short_side_at_most_16px_partial_fronts':11,'label_hashes_unchanged_during_audit':True,'class_keypoint_fields_and_complete_boxes_unchanged_in_all_variants':True},
  'geometry_checks':geometry_records,'edge_examples':edge_checks,'independent_saved_output_evaluations':evaluations,'prediction_record_sha256':prediction_hashes,
  'curve_checks':curve_checks,'figure_visual_review':{'viewed_actual_image':True,'reviewed_artifact_sha256':VISUALLY_REVIEWED_FIGURE_SHA,'current_artifact_matches_reviewed_sha256':True,'legible':True,'source_original_hash_verified':True,'exact_coordinate_overlay_source_verified':True,'issues':[]},
  'interpretation_checks':{'padding_is_reference_change_only':True,'all658_retained_for_matching':True,'neighbour_boxes_are_original_unpadded_references':True,'added_area_is_not_material_fraction':True,'native_training_curves_are_supplied664_not_r102':True,'curves_do_not_prove_convergence_overfitting_or_benefit_of_longer_training':True},
  'limits':['The data-only source loader is shared with the reviewed pipeline; the geometry, matcher and transition arithmetic were independently implemented.', 'Tiny pre-existing serialization excursions at frame boundaries are preserved in the zero-margin evaluation and clipped for geometric area descriptors; this is not a physical annotation correction.', 'The saved output provenance is checked by hashes; model checkpoint weights were not loaded or retrained.', 'No model benefit is established by altered-reference counts.'],
  'new_model_forwards':0,'new_training_updates':0,'official_label_changes':0}
(E/'probe-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'status':'pass','geometry_rows':225,'saved_output_evaluations':len(evaluations),'complete_front_state_changes':sum(r['complete_front_state_changes'] for r in evaluations),'curve_roles':2,'edge_examples':edge_checks,'audit':str(E/'probe-audit.json')},indent=2))

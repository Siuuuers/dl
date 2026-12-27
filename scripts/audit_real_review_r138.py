#!/usr/bin/env python3
"""Independent R138 bytes/row/geometry audit; does not import the R138 compiler."""
import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
sys.dont_write_bytecode = True

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--originals', type=Path, required=True)
parser.add_argument('--output-dir', type=Path, required=True)
args=parser.parse_args()
ROOT=Path(__file__).resolve().parents[1]
ORIGINALS=args.originals.resolve()
OUT=args.output_dir.resolve()
EVID=ROOT/'docs/thesis/evidence/real-review-r138'
QUEUE=ROOT/'docs/thesis/evidence/research-direction-r137/review-queue.json'
sys.path.insert(0,str(ROOT/'scripts'))
from evaluate_pose import parse_pose_labels
from verify_pose_candidate import check_geometry
from PIL import Image

checks=Counter(); failures=[]; hashes={}; per_image=[]
def demand(condition,group,detail):
    checks[group]+=1
    if not condition:failures.append({'group':group,'detail':detail})
def read(path):
    data=path.read_bytes();hashes[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)]=hashlib.sha256(data).hexdigest();return data
def js(path):return json.loads(read(path))
def sha(data):return hashlib.sha256(data).hexdigest()
def D(v):return Decimal(str(v))
def dec10(v):return format(v.quantize(Decimal('0.0000000001'),rounding=ROUND_HALF_EVEN),'f')
def replay(source,changes):
    # Independent Decimal normalization and literal preservation of every undeclared token.
    fields=source.split();changed=set()
    demand(set(changes)<= {'bbox_xyxy','left','right'},'decision_schema',str(changes))
    with localcontext() as ctx:
        ctx.prec=50
        if 'bbox_xyxy' in changes:
            x1,y1,x2,y2=map(D,changes['bbox_xyxy'])
            values=[(x1+x2)/D(2560),(y1+y2)/D(1440),(x2-x1)/D(1280),(y2-y1)/D(720)]
            for index,value in zip(range(1,5),values):fields[index]=dec10(value);changed.add(index)
        for name,start in [('left',5),('right',8)]:
            if name not in changes:continue
            x,y,v=changes[name];demand(v in [0,2],'decision_schema',f'{name} visibility {v}')
            if v==0:
                demand(x==y==0,'canonical_unknown_decisions',f'{name} {changes[name]}');fields[start:start+3]=['0','0','0']
            else:fields[start:start+3]=[dec10(D(x)/D(1280)),dec10(D(y)/D(720)),str(int(v))]
            changed.update(range(start,start+3))
    # Exact raw source line for no declared edits; only designated fields are reserialized.
    return (' '.join(fields) if changes else source),changed

def counts(objects):
    groups=Counter(sum(p[2]==2 for p in o['keypoints']) for o in objects)
    return {'rows':len(objects),'known_corner_groups':{str(k):groups[k] for k in range(3)},'known_corners':sum(k*v for k,v in groups.items())}
def git_bytes(path):return subprocess.run(['git','show',receipt['source_commit']+':'+path],cwd=ROOT,capture_output=True,check=True).stdout

queue=js(QUEUE);decisions=js(EVID/'decisions.json');ledger=js(EVID/'review-ledger.json');summary=js(EVID/'summary.json');receipt=js(EVID/'authenticated-inputs.json')
selected=queue['selected'];ids=[i['image_id'] for i in selected];byq={x['image_id']:x for x in selected};byd={x['image_id']:x for x in decisions['images']};byl={x['image_id']:x for x in ledger['images']};byr={x['image_id']:x for x in receipt['records']}
demand(len(ids)==6 and len(set(ids))==6,'fixed_selection','six unique selected photographs')
for name,items in [('decisions',decisions['images']),('ledger',ledger['images']),('receipt',receipt['records'])]:
    demand([x['image_id'] for x in items]==ids,'fixed_selection',name+' IDs/order')
for ob,name in [(decisions,'decisions'),(ledger,'ledger')]:demand(ob['selection_sha256']==sha(QUEUE.read_bytes()),'metadata_hash_binding',name+' queue SHA')
demand(ledger['decisions_sha256']==sha((EVID/'decisions.json').read_bytes()),'metadata_hash_binding','ledger decisions SHA')
demand(ledger['source_commit']==queue['upstream_commit']==receipt['upstream_commit'],'metadata_hash_binding','upstream source commit')
demand(ledger['source_repository']=='an94-doll/embedding_vision','metadata_hash_binding','upstream repository')
all_removed=[];known_removed=[];known_to_unknown=[];unknown_to_known=[];known_position_changes=[];held_occupied=[]
complete=[];held=[];all_changes=[];numeric_changes=[];complete_groups=Counter();complete_rows=0
source_total=candidate_total=source_known=candidate_known=0
for image_id in ids:
    q,d,l,r=byq[image_id],byd[image_id],byl[image_id],byr[image_id]
    image=read(ORIGINALS/(image_id+'.jpg'));original=read(ORIGINALS/(image_id+'.txt'));source=read(EVID/'source-labels'/(image_id+'.txt'));candidate=read(EVID/'candidate-labels'/(image_id+'.txt'))
    demand(sha(image)==q['image_sha256']==l['image_sha256']==r['image_sha256'],'source_sha_binding',image_id+' JPG')
    demand(sha(original)==sha(source)==q['source_label_sha256']==l['source_label_sha256']==r['label_sha256'],'source_sha_binding',image_id+' TXT')
    demand(sha(candidate)==l['candidate_label_sha256'],'candidate_sha_binding',image_id)
    demand(len(image)==r['image_bytes'] and len(source)==q['source_label_bytes'],'source_byte_lengths',image_id)
    with Image.open(ORIGINALS/(image_id+'.jpg')) as photo:demand(photo.size==(1280,720) and photo.format=='JPEG','actual_image_dimensions',image_id)
    sl=source.decode('utf-8').splitlines();cl=candidate.decode('utf-8').splitlines();n=len(sl)
    demand(all(x.strip() for x in sl+cl),'nonblank_rows',image_id)
    demand(n==q['unreviewed_source_counts']['rows']==r['rows']==d['source_rows']==l['source_rows'],'source_row_counts',image_id)
    demand(d['reviewed_all_source_rows'] is True,'all_rows_declared_reviewed',image_id)
    for name,rows in [('decisions',d['rows']),('ledger',l['rows'])]:demand([x['source_row'] for x in rows]==list(range(1,n+1)),'source_identity_exactly_once',image_id+' '+name)
    demand(d.get('additions',[])==[],'no_unrecorded_additions',image_id)
    before_objs=parse_pose_labels(source.decode(),1280,720,image_id+' source');after_objs=parse_pose_labels(candidate.decode(),1280,720,image_id+' candidate')
    check_geometry(before_objs,1280,720,image_id+' source');checks['existing_source_parser_geometry']+=1
    check_geometry(after_objs,1280,720,image_id+' candidate');checks['existing_candidate_parser_geometry']+=1
    before_counts,after_counts=counts(before_objs),counts(after_objs)
    demand(before_counts==l['source_counts'] and after_counts==l['candidate_counts'],'per_photo_recomputed_counts',image_id)
    demand(before_counts['known_corner_groups']==q['unreviewed_source_counts']['known_corner_groups'],'source_corner_group_binding',image_id)
    expected=[];removed=[];changed=[];phys_changed=[];outidx=0;point_changes=[]
    for before,dr,lr,bo in zip(sl,d['rows'],l['rows'],before_objs):
        row=dr['source_row'];tag=f'{image_id}/{row}';decision=dr['decision']
        demand(decision in ['retain','amend','hold','remove'],'decision_schema',tag)
        demand({k:v for k,v in lr.items() if k not in ['before_line','after_line','output_row']}==dr,'decision_to_ledger_exact',tag)
        demand(lr['before_line']==before,'exact_before_line',tag)
        if decision=='remove':
            demand(lr['after_line'] is None and lr['output_row'] is None,'removed_mapping_null',tag)
            demand(not dr.get('holds'),'no_occupied_hold_deleted',tag)
            removed.append(row);all_removed.append(tag)
            for side,point in zip(['left','right'],bo['keypoints']):
                if point[2]==2:known_removed.append({'image_id':image_id,'source_row':row,'side':side,'before':point})
            continue
        outidx+=1;changes=dr.get('changes',{});after,fields=replay(before,changes);expected.append(after)
        demand(lr['after_line']==after,'independent_decimal_exact_replay',tag)
        demand(lr['output_row']==outidx,'output_identity_exactly_once',tag)
        demand(outidx<=len(cl) and cl[outidx-1]==after,'candidate_line_mapping',tag)
        bt,at=before.split(),after.split()
        for k in range(11):
            if k not in fields:demand(at[k]==bt[k],'undeclared_tokens_exactly_preserved',tag+' field '+str(k))
        if after!=before:changed.append(row);all_changes.append(tag)
        if any(D(a)!=D(b) for a,b in zip(at,bt)):phys_changed.append(row);numeric_changes.append(tag)
        for side,start in [('left',5),('right',8)]:
            bv,av=int(D(bt[start+2])),int(D(at[start+2]))
            old=[float(D(bt[start])*1280),float(D(bt[start+1])*720),bv];new=[float(D(at[start])*1280),float(D(at[start+1])*720),av]
            rec={'image_id':image_id,'source_row':row,'side':side,'before':old,'after':new}
            if bv==2 and av==0:known_to_unknown.append(rec)
            if bv==0 and av==2:unknown_to_known.append(rec)
            if bv==av==2 and (D(bt[start])!=D(at[start]) or D(bt[start+1])!=D(at[start+1])):known_position_changes.append(rec);point_changes.append(rec)
            if av==0:demand(D(at[start])==D(at[start+1])==0,'canonical_unknown_candidate',tag+' '+side)
        if decision=='hold':
            held_occupied.append(tag);demand(dr.get('holds') and l['whole_photo_status']=='hold' and l['training_admission'] is False,'held_occupied_preserved_unadmitted',tag)
        if decision=='retain':demand(not changes and before==after,'retains_unchanged',tag)
    demand(('\n'.join(expected)+'\n').encode()==candidate,'exact_candidate_bytes_reconstructed',image_id)
    demand(outidx==len(cl)==l['candidate_rows'],'candidate_row_counts',image_id)
    demand(changed==l['changed_retained_rows'] and removed==l['removed_source_rows'],'changed_removed_lists',image_id)
    demand(l['whole_photo_status']==d['whole_photo_status'] and l['holds']==d['whole_photo_holds'],'whole_photo_disposition_binding',image_id)
    demand(l['training_admission'] is False and l['human_adjudication'] is False,'admission_review_scope',image_id)
    if l['whole_photo_status']=='complete_candidate':
        complete.append(image_id);complete_rows+=len(cl);complete_groups.update({int(k):v for k,v in after_counts['known_corner_groups'].items()});demand(l['annotation_complete'] is True and not l['holds'] and not any(x['decision']=='hold' for x in d['rows']),'complete_photo_no_hidden_holds',image_id)
    else:
        held.append(image_id);demand(l['whole_photo_status']=='hold' and l['annotation_complete'] is False and bool(l['holds']),'whole_photo_holds_explicit',image_id)
    source_total+=n;candidate_total+=len(cl);source_known+=before_counts['known_corners'];candidate_known+=after_counts['known_corners']
    per_image.append({'image_id':image_id,'source_rows':n,'candidate_rows':len(cl),'changed_retained':len(changed),'numerically_changed_retained':len(phys_changed),'removed_source_rows':removed,'source_known_corners':before_counts['known_corners'],'candidate_known_corners':after_counts['known_corners'],'status':l['whole_photo_status']})
expected_summary={'source_rows':source_total,'candidate_rows_including_holds':candidate_total,'changed_retained_rows':len(all_changes),'removed_rows':len(all_removed),'source_known_corners':source_known,'candidate_known_corners_including_holds':candidate_known,'complete_candidate_ids':complete,'complete_candidate_rows':complete_rows,'complete_candidate_corner_groups':{str(k):complete_groups[k] for k in range(3)},'held_photo_ids':held,'training_admitted_images':0,'native_training_executed':False}
for k,v in expected_summary.items():demand(summary[k]==v,'summary_recomputed',k)
demand(all_removed==['frame_0226/43','frame_0263/34','frame_0263/36','frame_0263/37'],'explicit_removal_set','four declared removals')
demand(source_known-len(known_removed)-len(known_to_unknown)+len(unknown_to_known)==candidate_known,'corner_change_conservation','known corner accounting')
demand(ledger['model_forwards']==ledger['optimizer_updates']==0,'audit_scope','ledger execution scope')
# Inspect the accepted inventory and working-tree paths, without materializing/modifying data.
inv_path='docs/thesis/evidence/training-labels-r113/training-inventory.json';inv_bytes=git_bytes(inv_path);inventory=json.loads(inv_bytes);inv_ids={x['id'] for x in inventory}
demand(len(inventory)==len(inv_ids)==142,'accepted_training_inventory','142 existing identities')
demand(not set(ids)&inv_ids,'selected_images_not_training_admitted','all six absent from accepted inventory')
overlay=json.loads(git_bytes('data/reviews/training-fronts-2026-12-03-r113/manifest.json'))
demand(sha(inv_bytes)==overlay['source']['train_inventory_sha256'],'accepted_training_inventory','inventory authenticated by accepted overlay')
status=subprocess.run(['git','status','--porcelain','--','data',inv_path],cwd=ROOT,capture_output=True,text=True,check=True).stdout
demand(not status.strip(),'accepted_training_unchanged','no working-tree changes to data or accepted inventory')
# Recheck inspected artifact hashes to catch concurrent changes during the audit.
for name,digest in list(hashes.items()):
    path=Path(name) if name.startswith('/') else ROOT/name
    demand(sha(path.read_bytes())==digest,'stable_inputs_during_audit',name)
result={'schema':'r138-independent-serialization-audit-v1','status':'pass' if not failures else 'fail','scope':'Independent source binding, Decimal serialization replay, row mapping, geometry and count audit; not a new six-photo semantic review. No native loader, model, optimizer or browser execution.','compiler_imported_or_called':False,'existing_validators_used':['evaluate_pose.parse_pose_labels','verify_pose_candidate.check_geometry'],'checks_by_group':dict(checks),'check_count':sum(checks.values()),'failures':failures,'totals':expected_summary,'numerically_changed_retained_rows':len(numeric_changes),'known_corner_accounting':{'removed_with_deleted_rows':len(known_removed),'retained_known_to_unknown':len(known_to_unknown),'retained_unknown_to_known':len(unknown_to_known),'retained_known_coordinate_changes':len(known_position_changes)},'known_corner_flag_changes':known_to_unknown+unknown_to_known,'known_corners_removed_with_rows':known_removed,'held_occupied_rows_preserved':held_occupied,'images':per_image,'accepted_training_inventory_sha256':sha(inv_bytes),'selected_ids_absent_from_accepted_train':True,'docs_review':{'status':'separate_record','path':'docs-review.json'},'input_sha256':hashes,'execution':{'model_forwards':0,'optimizer_updates':0,'native_training_loaders':0,'browser_checks':0,'repository_writes':0}}
OUT.mkdir(parents=True,exist_ok=True);(OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n');(OUT/'point-coordinate-changes.json').write_text(json.dumps(known_position_changes,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ['status','check_count','failures','totals','known_corner_accounting','images']},indent=2))
if failures:sys.exit(1)

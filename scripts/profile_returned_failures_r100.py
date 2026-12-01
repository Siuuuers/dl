#!/usr/bin/env python3
"""Profile fixed R98 outputs and image descriptors; zero model calls and no relabeling."""
import argparse, collections, gzip, hashlib, json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import sobel
from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou

W,H=1280,720
ROLES=('reference','candidate')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def dump(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
 path.write_bytes(gzip.compress(data,mtime=0) if path.suffix=='.gz' else data)

def ious(boxes,box):
 b=np.asarray(boxes,dtype=np.float64).reshape(-1,4);g=np.asarray(box,dtype=np.float64)
 inter=np.maximum(0,np.minimum(b[:,2:],g[2:])-np.maximum(b[:,:2],g[:2])).prod(1)
 area=np.maximum(0,b[:,2:]-b[:,:2]).prod(1);ga=max(0,g[2]-g[0])*max(0,g[3]-g[1])
 return np.divide(inter,area+ga-inter,out=np.zeros_like(inter),where=area+ga-inter>0)

def independent_match(gold,preds):
 unused=set(range(len(gold)));matches=[];used=set()
 for pi in sorted(range(len(preds)),key=lambda k:(-preds[k]['confidence'],k)):
  candidates=[(gi,_box_iou(preds[pi]['bbox_xyxy'],gold[gi]['bbox_xyxy'])) for gi in unused]
  candidates=[(gi,v) for gi,v in candidates if v>=.5]
  if candidates:
   gi,v=min(candidates,key=lambda t:(-t[1],t[0]));unused.remove(gi);used.add(pi);matches.append({'gold_index':gi,'prediction_index':pi,'iou':v})
 extra=[i for i in range(len(preds)) if i not in used]
 dup=[i for i in extra if any(_box_iou(preds[i]['bbox_xyxy'],gold[m['gold_index']]['bbox_xyxy'])>=.5 for m in matches)]
 return {'fn':len(unused),'duplicate_fp':len(dup),'other_fp':len(extra)-len(dup),'matches':matches,'unmatched':extra,'duplicates':dup}

def suppress(records,order):
 kept=[]
 for i in order:
  if not any(_box_iou(records[i]['bbox_xyxy'],records[j]['bbox_xyxy'])>.5 for j in kept):kept.append(i)
 return kept

def image_features(image,box,occupied):
 x1,y1,x2,y2=box;a=max(0,int(math.floor(x1)));b=max(0,int(math.floor(y1)));c=min(W,int(math.ceil(x2)));d=min(H,int(math.ceil(y2)))
 crop=image[b:d,a:c]
 if crop.size==0:return {'weighted_rgb_mean':None,'weighted_rgb_std':None,'mean_gradient_px':None,'ring_abs_mean_difference':None,'ring_pixels':0}
 gray=crop@np.array([.2126,.7152,.0722]);sx=sobel(gray,axis=1,mode='nearest')/8;sy=sobel(gray,axis=0,mode='nearest')/8
 pad=8;aa=max(0,a-pad);bb=max(0,b-pad);cc=min(W,c+pad);dd=min(H,d+pad)
 ring=(~occupied[bb:dd,aa:cc]).copy();ring[max(0,b-bb):d-bb,max(0,a-aa):c-aa]=False
 outer=image[bb:dd,aa:cc]@np.array([.2126,.7152,.0722]);vals=outer[ring]
 return {'weighted_rgb_mean':float(gray.mean()),'weighted_rgb_std':float(gray.std()),'mean_gradient_px':float(np.hypot(sx,sy).mean()),'ring_abs_mean_difference':float(abs(gray.mean()-vals.mean())) if len(vals)>=8 else None,'ring_pixels':int(len(vals))}

def geometry(box,allboxes,index):
 x1,y1,x2,y2=box;width=x2-x1;height=y2-y1
 overlaps=[_box_iou(box,b) for j,b in enumerate(allboxes) if j!=index]
 gaps=[]
 for j,b in enumerate(allboxes):
  if j==index:continue
  dx=max(x1-b[2],b[0]-x2,0);dy=max(y1-b[3],b[1]-y2,0);gaps.append(math.hypot(dx,dy))
 border=min(x1,y1,W-x2,H-y2)
 return {'width_px':width,'height_px':height,'short_side_px':min(width,height),'area_px2':width*height,'aspect_width_over_height':width/height,'min_border_distance_px':border,'border_touch_1px':border<=1,'nearest_reference_gap_px':min(gaps) if gaps else None,'max_other_reference_iou':max(overlaps) if overlaps else 0}

def describe(rows):
 out={'fronts':len(rows),'photographs':len({r['image'] for r in rows}),'detected':sum(r['detected'] for r in rows),'misses':sum(not r['detected'] for r in rows)}
 out['recall']=out['detected']/len(rows) if rows else None
 out['miss_mechanisms']=dict(collections.Counter(r['mechanism'] for r in rows if not r['detected']))
 for field in ['width_px','height_px','short_side_px','area_px2','weighted_rgb_mean','weighted_rgb_std','mean_gradient_px','ring_abs_mean_difference']:
  out[field]={}
  for label,selection in [('detected',[r for r in rows if r['detected']]),('missed',[r for r in rows if not r['detected']])]:
   values=[r[field] for r in selection if r.get(field) is not None]
   out[field][label]={'n':len(values),'median':float(np.median(values)) if values else None}
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--return-root',type=Path,required=True);p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--output',type=Path,required=True);p.add_argument('--image-root',type=Path);a=p.parse_args()
 ev=a.return_root/'evaluation';summary=read(ev/'summary.json')
 for name,want in summary['evidence_sha256'].items():assert sha(ev/name)==want,(name,'hash differs')
 details=json.load(gzip.open(ev/'details.json.gz','rt'));arrays=np.load(ev/'native-stage-arrays.npz',allow_pickle=False)
 labels_hashes=read(a.repo/'docs/thesis/evidence/suppression-probe-r99/summary.json')['reference_label_hashes']['r73']
 gold={};features={};inputs={};image_ids=sorted(details['predictions']['reference']['one2one'])
 traces=read(ev/'traces.json');trace_map={(x['role'],x['head'],x['image_id']):x for x in traces}
 for image_id in image_ids:
  lp=a.repo/'data/reviews/fronts-2026-11-29-r73/labels'/f'{image_id}.txt';assert sha(lp)==labels_hashes[image_id]
  gold[image_id]=parse_pose_labels(lp.read_text(),W,H,str(lp))
  ip=(a.image_root or a.repo/'data/images/val')/f'{image_id}.png';assert sha(ip)==trace_map['reference','one2one',image_id]['image_sha256']
  image=np.asarray(Image.open(ip).convert('RGB'),dtype=np.float64);assert image.shape==(H,W,3)
  occupied=np.zeros((H,W),bool);boxes=[g['bbox_xyxy'] for g in gold[image_id]]
  for x1,y1,x2,y2 in boxes:occupied[max(0,math.floor(y1)):min(H,math.ceil(y2)),max(0,math.floor(x1)):min(W,math.ceil(x2))]=True
  for gi,g in enumerate(gold[image_id]):
   rid=f'{image_id}/R{gi+1:03d}';features[rid]={'reference_id':rid,'image':image_id,'reference_index':gi,'bbox_xyxy':g['bbox_xyxy'],'known_corners':sum(k[2]==2 for k in g['keypoints']),**geometry(g['bbox_xyxy'],boxes,gi),**image_features(image,g['bbox_xyxy'],occupied)}
  inputs[image_id]={'image_sha256':sha(ip),'reference_sha256':sha(lp)}
 assert len(features)==658 and sum(r['known_corners']<2 for r in features.values())==75
 rows=[];extras=[];oracle={};validity={};replay=[]
 for role in ROLES:
  oracle[role]={'fn':0,'duplicate_fp':0,'other_fp':0,'gained':[],'lost':[]}
  validity[role]={'fn':0,'duplicate_fp':0,'other_fp':0,'removed':[],'matched_reference_anchor_identities_preserved':True}
  for image_id in image_ids:
   g=gold[image_id];preds=details['predictions'][role]['one2one'][image_id];native=details['native_predictions'][role]['one2one'][image_id]
   stored=details['references']['r73'][role]['one2one']['per_image'][image_id];sc=independent_match(g,preds)
   for k in ['fn','duplicate_fp','other_fp']:assert sc[k]==stored[k],(role,image_id,k)
   assert [(m['gold_index'],m['prediction_index']) for m in sc['matches']]==[(m['gold_index'],m['prediction_index']) for m in stored['matches']]
   assert all(abs(m['iou']-n['iou'])<1e-12 for m,n in zip(sc['matches'],stored['matches']))
   replay.append({'role':role,'image':image_id,'matching_identity_and_counts_exact':True})
   matched={m['gold_index']:m for m in sc['matches']};final_ids=details['final_anchor_ids'][role]['one2one'][image_id]
   valid_ids=[i for i,r in enumerate(preds) if r['bbox_xyxy'][2]>r['bbox_xyxy'][0] and r['bbox_xyxy'][3]>r['bbox_xyxy'][1]]
   vc=independent_match(g,[preds[i] for i in valid_ids])
   before={(m['gold_index'],final_ids[m['prediction_index']]) for m in sc['matches']}
   after={(m['gold_index'],final_ids[valid_ids[m['prediction_index']]]) for m in vc['matches']}
   assert before==after,(role,image_id,'nonpositive-area removal changed matches')
   for k in ['fn','duplicate_fp','other_fp']:validity[role][k]+=vc[k]
   validity[role]['removed'] += [{'image':image_id,'anchor':int(final_ids[i]),'prediction':preds[i]} for i in range(len(preds)) if i not in valid_ids]
   key=f'{role}/one2one/{image_id}/';dec=arrays[key+'decoded'][0];pool=arrays[key+'pool_anchor_ids'];selected=arrays[key+'selected_anchor_ids'];boxes=dec[:4].T.copy();boxes[:,[1,3]]-=np.float32(8);boxes[:,[0,2]]=np.clip(boxes[:,[0,2]],0,W);boxes[:,[1,3]]=np.clip(boxes[:,[1,3]],0,H);scores=dec[4]
   assert boxes.shape==(19320,4) and len(pool)==300
   assert np.array_equal(dec[:4,pool].T,arrays[key+'stage_input'][0,:,:4])
   assert len(selected)==len(native) and len(final_ids)==len(preds)
   assert selected.tolist()==details['native_anchor_ids'][role]['one2one'][image_id]
   assert all(np.array_equal(boxes[idx],np.array(rec['bbox_xyxy'],dtype=np.float32)) and float(scores[idx])==rec['confidence'] for idx,rec in zip(selected,native))
   pool_set=set(map(int,pool));final_set=set(map(int,final_ids));selected_set=set(map(int,selected))
   for gi,ref in enumerate(g):
    rid=f'{image_id}/R{gi+1:03d}';ov=ious(boxes,ref['bbox_xyxy']);eligible=np.flatnonzero(ov>=.5);in_pool=[int(i) for i in eligible if int(i) in pool_set];above=[i for i in in_pool if scores[i]>.25];retained=[i for i in above if i in final_set]
    detected=gi in matched
    if detected:mechanism='matched'
    elif not len(eligible):mechanism='geometry'
    elif not in_pool:mechanism='top300'
    elif not above:mechanism='score'
    elif not retained:mechanism='suppression'
    else:mechanism='matching_competition'
    best_geo=int(np.argmax(ov));best_score=max(in_pool,key=lambda i:(float(scores[i]),-i)) if in_pool else None
    selected_best=max(above,key=lambda i:(float(scores[i]),-i)) if above else None
    f={**features[rid],'role':role,'detected':detected,'mechanism':mechanism,'matched_anchor':int(final_ids[matched[gi]['prediction_index']]) if detected else None,'max_dense_iou':float(ov[best_geo]),'best_geometry_anchor':best_geo,'best_geometry_box':boxes[best_geo].astype(float).tolist(),'best_geometry_score':float(scores[best_geo]),'best_dense_eligible_score':float(max(scores[eligible])) if len(eligible) else None,'eligible_dense_candidates':len(eligible),'eligible_top300_candidates':len(in_pool),'eligible_above_gate':len(above),'best_eligible_anchor':best_score,'best_eligible_score':float(scores[best_score]) if best_score is not None else None,'best_eligible_iou':float(ov[best_score]) if best_score is not None else None,'best_eligible_box':boxes[best_score].astype(float).tolist() if best_score is not None else None,'one_pixel_vertical_shift_iou':max(0,(features[rid]['height_px']-1)/(features[rid]['height_px']+1))}
    f['actual_suppressions']=[]
    if not detected and above:
     for entry in details['suppression'][role]['one2one'][image_id]['postclip_050_suppressed']:
      ni=entry['native_prediction_index'];si=entry['suppressor_native_prediction_index'];anchor=int(selected[ni]);sanchor=int(selected[si])
      if anchor in above:f['actual_suppressions'].append({'useful_anchor':anchor,'useful_iou':float(ov[anchor]),'useful_score':float(scores[anchor]),'suppressor_anchor':sanchor,'suppressor_iou':float(ov[sanchor]),'suppressor_score':float(scores[sanchor]),'suppressor_box':boxes[sanchor].astype(float).tolist(),'mutual_iou':entry['iou']})
    rows.append(f)
   for pi in sc['unmatched']:
    rec=preds[pi];over=[_box_iou(rec['bbox_xyxy'],ref['bbox_xyxy']) for ref in g];gi=max(range(len(g)),key=lambda i:over[i]) if g else None;maxiou=over[gi] if gi is not None else 0;box=rec['bbox_xyxy'];rid=f'{image_id}/R{gi+1:03d}' if maxiou>0 else None
    extra={'role':role,'image':image_id,'prediction_index':pi,'anchor':int(final_ids[pi]),'category':'duplicate' if pi in sc['duplicates'] else 'other','prediction':rec,'max_reference_iou':maxiou,'nearest_overlapping_reference':rid,'associated_reference_detected':gi in matched if rid else None,'associated_reference_box':g[gi]['bbox_xyxy'] if rid else None,'associated_known_corners':features[rid]['known_corners'] if rid else None,'width_ratio_to_reference':(box[2]-box[0])/features[rid]['width_px'] if rid else None,'height_ratio_to_reference':(box[3]-box[1])/features[rid]['height_px'] if rid else None,'border_touch_1px':min(box[0],box[1],W-box[2],H-box[3])<=1,'overlapping_reference_count':sum(v>0 for v in over)}
    extras.append(extra)
   qualities=[max((_box_iou(r['bbox_xyxy'],x['bbox_xyxy']) for x in g),default=0) for r in native]
   order=sorted(range(len(native)),key=lambda i:(-qualities[i],-native[i]['confidence'],i))
   kept=suppress(native,order);osc=independent_match(g,[native[i] for i in kept]);before=set(matched);after={m['gold_index'] for m in osc['matches']}
   for k in ['fn','duplicate_fp','other_fp']:oracle[role][k]+=osc[k]
   oracle[role]['gained'] += [f'{image_id}/R{i+1:03d}' for i in sorted(after-before)]
   oracle[role]['lost'] += [f'{image_id}/R{i+1:03d}' for i in sorted(before-after)]
 controls=[]
 for role in ROLES:
  rr=[r for r in rows if r['role']==role]
  for r in rr:
   if r['detected']:continue
   candidates=[c for c in rr if c['detected'] and c['image']==r['image'] and c['known_corners']==r['known_corners']]
   if not candidates:continue
   cost=lambda c:(math.log(c['width_px']/r['width_px'])**2+math.log(c['height_px']/r['height_px'])**2,c['reference_id'])
   c=min(candidates,key=cost);controls.append({'role':role,'miss':r['reference_id'],'control':c['reference_id'],'same_image':True,'same_known_corner_count':True,'log_geometry_distance_squared':cost(c)[0],'weighted_rgb_mean_difference_miss_minus_control':r['weighted_rgb_mean']-c['weighted_rgb_mean'],'gradient_difference_miss_minus_control':r['mean_gradient_px']-c['mean_gradient_px']})
 cohorts={}
 for role in ROLES:
  rr=[r for r in rows if r['role']==role];partial=[r for r in rr if r['known_corners']<2]
  cohorts[role]={'all':describe(rr),'partial':describe(partial),'partial_short_side_le16':describe([r for r in partial if r['short_side_px']<=16]),'partial_short_side_gt16':describe([r for r in partial if r['short_side_px']>16]),'partial_interior_short_side_gt16':describe([r for r in partial if r['short_side_px']>16 and not r['border_touch_1px']]),'partial_border':describe([r for r in partial if r['border_touch_1px']]),'partial_interior':describe([r for r in partial if not r['border_touch_1px']]),'complete':describe([r for r in rr if r['known_corners']==2])}
 extra_summary={}
 for role in ROLES:
  rr=[r for r in extras if r['role']==role and r['category']=='other'];associated=[r for r in rr if r['nearest_overlapping_reference']];pa=[r for r in associated if r['associated_known_corners']<2]
  extra_summary[role]={'other_extras':len(rr),'any_reference_overlap':len(associated),'partial_reference_association':len(pa),'complete_reference_association':len(associated)-len(pa),'no_reference_overlap':len(rr)-len(associated),'partial_width_ratio_gt1_5':sum(r['width_ratio_to_reference']>1.5 for r in pa),'partial_median_width_ratio':float(np.median([r['width_ratio_to_reference'] for r in pa])) if pa else None,'partial_median_height_ratio':float(np.median([r['height_ratio_to_reference'] for r in pa])) if pa else None,'border_touch_1px':sum(r['border_touch_1px'] for r in rr),'photographs':len({r['image'] for r in rr})}
 out={'schema':'returned-failure-profile-r100-v1','source_return':'PR175/7cff91176c761a871b3221ce5bd8f9057505a14a','evidence_hashes':{name:sha(ev/name) for name in summary['evidence_sha256']},'inputs':inputs,'primary_reference':'r73','same_development_photographs':20,'replayed_image_model_comparisons':len(replay),'dense_candidate_pool_per_image':19320,'model_forwards':0,'training_updates':0,'descriptor_protocol':{'thinness_cutoff_px':16,'thinness_interpretation':'Descriptive stratum, not a physical detectability threshold; no references excluded from main totals.','border_touch_px':1,'roi_rasterization':'floor left/top, ceil right/bottom, clipped to image; includes all pixels touched by the rectangular annotation, including possible occluders','weighted_rgb':'0.2126R+0.7152G+0.0722B on encoded RGB values, not calibrated luminance','gradient':'Mean magnitude of Sobel derivatives divided by8 inside reference ROI with replicated edge values; texture proxy, not boundary visibility or blur','ring':'8px exterior rectangular ring with all annotated reference boxes excluded; require8ringpixels','controls':'Detected same-image same-corner-count front minimizing squared log width/height ratios; may reuse controls; descriptive, not independent pairs.','oracle':'Ground-truth max-IoU ordering for NMS over unchanged >0.25 native one2one pool; original output scores and matching preserved. Requires reference labels and is not deployable.'},'cohorts':cohorts,'other_extras':extra_summary,'oracle_quality_ordering':oracle,'nonpositive_area_filter_probe':validity,'limitations':['Photometric ROI includes any occluder pixels inside a reference rectangle.','Appearance correlations do not establish causal illumination, distance, material or occlusion mechanisms.','Corner availability is not a measured occlusion fraction.','Retrospective repeated development analysis; photo/session dependence remains.','Oracle ranking is a diagnostic and cannot recover candidates removed by the score gate.']}
 dump(a.output/'summary.json',out);dump(a.output/'cases.json.gz',{'fronts':rows,'unmatched':extras,'same_image_controls':controls,'replay':replay})
 print(json.dumps({'cohorts':{role:{k:{f:v[f] for f in ['fronts','detected','misses','miss_mechanisms']} for k,v in cohorts[role].items()} for role in ROLES},'other_extras':extra_summary,'oracle':oracle,'validity_probe':validity},indent=2))
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Render unenhanced, labelled image crops for the R100 case review.

Requires the verified original PNGs and the two saved profile outputs.
All crops retain original coordinates; enlargement uses nearest-neighbour
display only. Boxes are annotations or cached predictions, never new labels.
"""
from pathlib import Path
import argparse,gzip,hashlib,json,math
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
parser=argparse.ArgumentParser()
parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
parser.add_argument('--image-root',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--include-inventory',action='store_true',help='Also render every missed and unmatched case for internal review.')
args=parser.parse_args();repo=args.repo;out=args.output;out.mkdir(parents=True,exist_ok=True)
profile=json.loads((repo/'docs/thesis/evidence/visual-profile-r100/summary.json').read_text())
for iid,entry in profile['inputs'].items():
 assert hashlib.sha256((args.image_root/(iid+'.png')).read_bytes()).hexdigest()==entry['image_sha256'],iid
fresh=json.load(gzip.open(repo/'docs/thesis/evidence/visual-profile-r100/cases.json.gz','rt'))
hist=json.load(gzip.open(repo/'docs/thesis/evidence/failure-profile-r100/cases.json.gz','rt'))
fr={(r['role'],r['reference_id']):r for r in fresh['fronts']};hr={r['reference']:r for r in hist['development']}
images={p.stem:np.asarray(Image.open(p).convert('RGB')) for p in args.image_root.glob('*.png')}

def panel(ax,rid,mode='front',extra=None):
 h=hr[rid] if rid else None
 r=fr.get(('reference',rid));c=fr.get(('candidate',rid))
 box=(h['bbox_xyxy'] if h else extra['prediction']['bbox_xyxy'])
 if extra:
  pb=extra['prediction']['bbox_xyxy'];extent=[min(box[0],pb[0]),min(box[1],pb[1]),max(box[2],pb[2]),max(box[3],pb[3])]
 else:extent=box
 x1,y1,x2,y2=extent;cx=(x1+x2)/2;cy=(y1+y2)/2;ww=max(180,(x2-x1)*1.7);hh=max(100,(y2-y1)*2.5)
 left=max(0,cx-ww/2);right=min(1280,cx+ww/2);top=max(0,cy-hh/2);bottom=min(720,cy+hh/2)
 image_id=(h['image'] if h else extra['image']);ax.imshow(images[image_id],interpolation='nearest');ax.set_xlim(left,right);ax.set_ylim(bottom,top)
 if h:
  ax.add_patch(Rectangle((box[0],box[1]),box[2]-box[0],box[3]-box[1],fill=False,edgecolor='#25e64b',linewidth=1.6))
  for k in h['keypoints']:
   if k[2]==2:ax.scatter(k[0],k[1],s=18,c='#25e64b')
 if extra:
  pb=extra['prediction']['bbox_xyxy'];ax.add_patch(Rectangle((pb[0],pb[1]),pb[2]-pb[0],pb[3]-pb[1],fill=False,edgecolor='#ff3b30',linewidth=1.4))
  title=f"{extra['image']}  anchor {extra['anchor']}  {extra['category']}\nscore {extra['prediction']['confidence']:.3f}; best IoU {extra['max_reference_iou']:.3f}; {rid or 'no reference overlap'}"
 else:
  if c['best_eligible_box']:
   pb=c['best_eligible_box'];ax.add_patch(Rectangle((pb[0],pb[1]),pb[2]-pb[0],pb[3]-pb[1],fill=False,edgecolor='#00bbff',linestyle='--',linewidth=1.2))
  else:
   pb=c['best_geometry_box'];ax.add_patch(Rectangle((pb[0],pb[1]),pb[2]-pb[0],pb[3]-pb[1],fill=False,edgecolor='#ffc400',linestyle='--',linewidth=1.2))
  title=f"{rid}: {h['width_px']:.1f} x {h['height_px']:.1f}px; known corners {h['known_corners']}\nhistorical {'hit' if h['detected_historical_qfl'] else 'MISS'}; fresh ref {r['mechanism']}, cand {c['mechanism']}"
  score=c['best_eligible_score'];title+=f"; best eligible p={score:.3f}" if score is not None else '; no eligible top300'
 ax.set_title(title,fontsize=9,loc='left');ax.tick_params(labelsize=7)

def pages(items,prefix,extra=False):
 paths=[]
 for start in range(0,len(items),6):
  batch=items[start:start+6];fig,axs=plt.subplots(3,2,figsize=(14,10),dpi=135)
  for ax,item in zip(axs.flat,batch):panel(ax,item['nearest_overlapping_reference'] if extra else item,extra=item if extra else None)
  for ax in list(axs.flat)[len(batch):]:ax.axis('off')
  fig.suptitle('Original RGB pixels. Green: reference box and known corners; red: unmatched output; blue dashed: eligible candidate; yellow: best geometry.',fontsize=10)
  fig.tight_layout(rect=[0,0,1,.97]);path=out/f'{prefix}-{start//6+1:02d}.png';fig.savefig(path);plt.close(fig);paths.append(path.name)
 return paths
miss_ids=sorted({r['reference_id'] for r in fresh['fronts'] if not r['detected']}|{r['reference'] for r in hist['development'] if not r['detected_historical_qfl']})
extra=[r for r in fresh['unmatched'] if r['role']=='reference']
extra_keys={(r['image'],r['anchor']) for r in extra};extra +=[r for r in fresh['unmatched'] if r['role']=='candidate' and (r['image'],r['anchor']) not in extra_keys]
controls=['new_000010/R032','new_000010/R013','new_000010/R014','new_000053/R002','new_000008/R033','new_000008/R034','new_000010/R033','new_000011/R058','new_000087/R048','new_000009/R056','new_000008/R001']
manifest={'schema':'visual-review-render-r100-v1','image_hashes_verified':profile['inputs'],'miss_ids':miss_ids,'miss_pages':pages(miss_ids,'misses') if args.include_inventory else [],'unmatched_count':len(extra),'extra_pages':pages(extra,'extras',True) if args.include_inventory else [],'selected_control_pages':pages(controls,'selected'),'selected_reference_ids':controls,'limits':['Unenhanced source RGB with original pixel axes. Display enlargement adds no observations.','Selected cases illustrate mechanisms and do not estimate their population prevalence.','Any reference rectangle can include occluder pixels.','Extra association means greatest positive box IoU, not a verified physical ownership label.']}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))

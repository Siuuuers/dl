#!/usr/bin/env python3
"""Original-raster case panels and post-filter-only measurements for R76."""
from pathlib import Path
import copy
import gzip
import hashlib
import json
import math
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib import patheffects
from PIL import Image
import numpy as np

BASE=Path('/workspace/scratch/feca962dcc27/r76-case-review')
EVIDENCE=Path('/workspace/scratch/feca962dcc27/r76-return/evidence')
ARMS=('native_decay','constant_many')
COLORS={'native_decay':'#00a9d7','constant_many':'#f17113'}
REF='#2cc762'
CASES=[('new_000008',7,'recovered detection'),('new_000010',32,'recovered detection'),
       ('new_000008',4,'five-pixel gain'),('new_000010',2,'five-pixel gain'),
       ('new_000008',5,'five-pixel loss'),('new_000008',6,'five-pixel loss'),
       ('new_000008',32,'five-pixel loss'),('new_000055',20,'five-pixel loss'),
       ('new_000059',1,'five-pixel loss')]

def read(name): return json.loads((EVIDENCE/name).read_bytes())
def compressed(name): return json.loads(gzip.decompress((EVIDENCE/(name+'.json.gz')).read_bytes()))
def sha(raw): return hashlib.sha256(raw).hexdigest()
def iou(a,b):
    ix=max(0,min(a[2],b[2])-max(a[0],b[0]));iy=max(0,min(a[3],b[3])-max(a[1],b[1]))
    intersection=ix*iy
    union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-intersection
    return intersection/union if union>0 else 0.
def labels(image):
    data=(EVIDENCE/'source/data/reviews/fronts-2026-11-29-r73/labels'/(image+'.txt')).read_bytes()
    result=[]
    for n,line in enumerate(data.decode().splitlines(),1):
        if not line.strip():continue
        q=list(map(float,line.split()));cx,cy,w,h=q[1:5]
        result.append({'reference_id':f'R{n:03d}','bbox_xyxy':[(cx-w/2)*1280,(cy-h/2)*720,(cx+w/2)*1280,(cy+h/2)*720],
                       'keypoints':[[q[5]*1280,q[6]*720,int(q[7])],[q[8]*1280,q[9]*720,int(q[10])]]})
    return result,data
def inverse(p):
    result=copy.deepcopy(p);box=p['bbox_xyxy']
    result['bbox_xyxy']=[1280-box[2],box[1],1280-box[0],box[3]]
    result['keypoints']=[[1280-p['keypoints'][j][0],p['keypoints'][j][1],p['keypoints'][j][2]] for j in (1,0)]
    return result
def nms(pool):
    kept=[]
    for i in sorted(range(len(pool)),key=lambda n:(-pool[n]['confidence'],n)):
        if not any(iou(pool[i]['bbox_xyxy'],pool[j]['bbox_xyxy'])>.7 for j in kept):kept.append(i)
    return [{**pool[i],'primary_prediction_id':i+1}for i in kept]
def error_details(gold,pred):
    result=[]
    for slot,(truth,point) in enumerate(zip(gold['keypoints'],pred['keypoints'])):
        available=truth[2]==2
        accepted=point[2]>=.5 and 0<=point[0]<1280 and 0<=point[1]<720
        dx,dy=point[0]-truth[0],point[1]-truth[1]
        result.append({'slot':'left' if slot==0 else 'right','reference_available':available,'predicted_point_accepted':accepted,
                       'dx':dx if available else None,'dy':dy if available else None,'distance':math.hypot(dx,dy) if available else None})
    return result
def nearest_refs(golds,box):
    ranking=sorted([(iou(g['bbox_xyxy'],box),g['reference_id'])for g in golds],reverse=True)
    return [{'reference_id':r,'iou':v}for v,r in ranking[:3]]
def compact_pred(p,index,gold):
    return {'prediction_index':index,'primary_prediction_id':p.get('primary_prediction_id'),
            'confidence':p['confidence'],'bbox_xyxy':p['bbox_xyxy'],'iou':iou(p['bbox_xyxy'],gold['bbox_xyxy'])}

cases=compressed('cases')['r73'];predictions=compressed('predictions');native=compressed('native-predictions')
associations=compressed('associations');suppression=compressed('suppression')
image_ids=json.loads((BASE/'image-identities.json').read_text())
image_map={r['image']:r for r in image_ids['images']}
panels=BASE/'panels';panels.mkdir(exist_ok=True)
all_results=[]
for image,number,kind in CASES:
    golds,label_bytes=labels(image);gold=golds[number-1]
    image_path=Path(image_map[image]['path']);assert sha(image_path.read_bytes())==image_map[image]['sha256']
    raster=np.asarray(Image.open(image_path).convert('RGB'))
    record={'case':f'{image}/R{number:03d}','kind':kind,'reference':gold,'reference_label_sha256':sha(label_bytes),
            'image':image_map[image],'arms':{},'status':'numeric_panel_preparation_complete_visual_review_pending'}
    for arm in ARMS:
        pool=predictions[arm]['original'][image];averaged=predictions[arm]['two_view'][image]
        state={output:next(c for c in cases[arm][output] if c['image']==image and c['reference_index']==number-1)for output in ('original','two_view')}
        idx=state['original']['prediction_index']
        selected_as='matched prediction' if idx is not None else 'greatest-overlap retained prediction; not a match'
        ranking=sorted(range(len(pool)),key=lambda j:(-iou(pool[j]['bbox_xyxy'],gold['bbox_xyxy']),-pool[j]['confidence'],j))
        if idx is None:idx=ranking[0]
        p,avg=pool[idx],averaged[idx]
        assoc=associations[arm][image][idx];assert assoc['original_index']==idx and assoc['original_prediction_id']==p['primary_prediction_id']
        reflected_pool=nms([inverse(p)for p in native[arm]['reflected'][image] if p['confidence']>.25])
        assert [p['primary_prediction_id']for p in reflected_pool]==suppression[arm][image]['reflected']['retained_primary_prediction_ids']
        partner=reflected_pool[assoc['reflected_index']]if assoc['reflected_index']is not None else None
        if partner:
            assert abs(iou(p['bbox_xyxy'],partner['bbox_xyxy'])-assoc['box_iou'])<1e-12
            if assoc['status']=='averaged':
                for k in range(2):
                    for a in range(2):assert avg['keypoints'][k][a]==(p['keypoints'][k][a]+partner['keypoints'][k][a])/2
        returned_native=[p for p in native[arm]['original'][image]if p['confidence']>.25]
        r={'case_states':state,'selected_as':selected_as,'selected_index':idx,'original':p,'averaged':avg,
           'reference_iou':iou(p['bbox_xyxy'],gold['bbox_xyxy']),
           'box_side_error_px':{side:p['bbox_xyxy'][i]-gold['bbox_xyxy'][i]for i,side in enumerate(('left','top','right','bottom'))},
           'original_corner_errors':error_details(gold,p),'averaged_corner_errors':error_details(gold,avg),
           'association':assoc,'reflected_partner':partner,'original_nearest_references':nearest_refs(golds,p['bbox_xyxy']),
           'reflected_nearest_references':nearest_refs(golds,partner['bbox_xyxy'])if partner else None,
           'reflected_corner_errors':error_details(gold,partner)if partner else None,
           'returned_pool_support':{'postclip_at_iou_0_5':sum(iou(q['bbox_xyxy'],gold['bbox_xyxy'])>=.5 for q in pool),
                                    'native_returned_at_iou_0_5':sum(iou(q['bbox_xyxy'],gold['bbox_xyxy'])>=.5 for q in returned_native),
                                    'best_postclip_iou':iou(pool[ranking[0]]['bbox_xyxy'],gold['bbox_xyxy']),
                                    'best_native_returned_iou':max(iou(q['bbox_xyxy'],gold['bbox_xyxy'])for q in returned_native)},
           'top_retained_overlap_records':[compact_pred(pool[i],i,gold)for i in ranking[:3]]}
        r['display_as_target'] = state['original']['detected'] or r['reference_iou'] >= .1
        if not r['display_as_target']:
            r['selected_as'] = 'pool maximum only; overlap too small to treat this as a target-localizing hypothesis'
            r['original_corner_errors'] = None
            r['averaged_corner_errors'] = None
            r['reflected_corner_errors'] = None
        r['selected_association_applies_to_target'] = r['display_as_target']
        if partner:
            partner_ranking=sorted([(iou(p['bbox_xyxy'],q['bbox_xyxy']),i)for i,q in enumerate(reflected_pool)],reverse=True)
            r['next_best_reflected_partner_iou']=partner_ranking[1][0]if len(partner_ranking)>1 else None
        record['arms'][arm]=r
    # Enough horizontal and vertical context for adjacent cassette fronts.
    boxes=[gold['bbox_xyxy']]+[r['original']['bbox_xyxy']for r in record['arms'].values()if r['reference_iou']>.02]
    x0=min(b[0]for b in boxes)-65;x1=max(b[2]for b in boxes)+65
    y0=min(b[1]for b in boxes)-55;y1=max(b[3]for b in boxes)+75
    if x1-x0<290: center=(x0+x1)/2;x0=center-145;x1=center+145
    if y1-y0<180: center=(y0+y1)/2;y0=center-90;y1=center+90
    crop=[max(0,math.floor(x0)),max(0,math.floor(y0)),min(1280,math.ceil(x1)),min(720,math.ceil(y1))]
    record['context_crop_xyxy']=crop
    fig=plt.figure(figsize=(16,9),dpi=125,facecolor='white')
    grid=fig.add_gridspec(2,3,left=.045,right=.985,bottom=.10,top=.86,wspace=.22,hspace=.34,height_ratios=[1,1.1])
    fig.suptitle(record['case']+'  |  '+kind,fontsize=16,fontweight='bold',x=.045,ha='left',y=.975)
    fig.text(.045,.93,'Green = frozen reference. Circle = original output; square = averaged output; white triangle/dashes = reflected partner.',fontsize=10)
    fig.text(.045,.902,'Cyan = native decay; orange = constant many. Arrows run from reference to averaged output. Pixel coordinates are unchanged.',fontsize=10)
    def image_axis(ax,bounds):
        ax.imshow(raster,interpolation='nearest',zorder=0)
        ax.set_xlim(bounds[0],bounds[2]);ax.set_ylim(bounds[3],bounds[1]);ax.set_aspect('equal')
        ax.tick_params(labelsize=8);ax.set_xlabel('original-image x [px]',fontsize=8)
    def box(ax,b,c,lw=1.7,ls='-'):
        ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor=c,linewidth=lw,linestyle=ls,zorder=4))
    def point(ax,q,c,marker='x',size=46,fill=True):
        if marker=='x':
            ax.scatter([q[0]],[q[1]],s=size,marker=marker,color=c,linewidths=1.5,zorder=8)
        else:
            ax.scatter([q[0]],[q[1]],s=size,marker=marker,facecolors=c if fill else 'none',
                       edgecolors=c,linewidths=1.5,zorder=8)
    def reference(ax):
        box(ax,gold['bbox_xyxy'],REF,2)
        for q in gold['keypoints']:
            if q[2]==2:point(ax,q,REF,'x',60)
    ax=fig.add_subplot(grid[0,0]);image_axis(ax,crop)
    for g in golds:
        b=g['bbox_xyxy']
        if b[2]<crop[0]or b[0]>crop[2]or b[3]<crop[1]or b[1]>crop[3]:continue
        if g is not gold:box(ax,b,'#b8bdc3',.7,':')
        tx=max(b[0]+3,crop[0]+2);ty=max(b[1]+10,crop[1]+10)
        ax.text(tx,ty,g['reference_id'],fontsize=7,color=REF if g is gold else 'white',
                bbox={'facecolor':'black','alpha':.6,'pad':1,'edgecolor':'none'},zorder=10)
    reference(ax);ax.set_title('Frozen reference and neighbouring fronts',fontsize=10)
    for col,arm in enumerate(ARMS,1):
        ax=fig.add_subplot(grid[0,col]);image_axis(ax,crop);reference(ax)
        r=record['arms'][arm];p=r['original'];avg=r['averaged'];c=COLORS[arm]
        if not r['display_as_target']:
            for nearby in predictions[arm]['original'][image]:
                b=nearby['bbox_xyxy']
                if b[2]>=crop[0]and b[0]<=crop[2]and b[3]>=crop[1]and b[1]<=crop[3]:box(ax,b,c,1.1,':')
            ax.set_title(f"{arm}: NO MATCH\nBest retained IoU {r['reference_iou']:.4f}; nearby outputs dotted",fontsize=10,color=c)
            continue
        if r['reflected_partner']:
            partner=r['reflected_partner'];box(ax,partner['bbox_xyxy'],'white',1.0,'--')
            for q in partner['keypoints']:point(ax,q,'white','^',36,False)
        box(ax,p['bbox_xyxy'],c,1.8)
        for k,(q,qavg)in enumerate(zip(p['keypoints'],avg['keypoints'])):
            point(ax,q,c,'o',42,False);point(ax,qavg,c,'s',20)
            truth=gold['keypoints'][k]
            if truth[2]==2:
                ax.annotate('',xy=qavg[:2],xytext=truth[:2],arrowprops={'arrowstyle':'->','color':c,'lw':1.2},zorder=9)
        detected=r['case_states']['original']['detected']
        ax.set_title(f"{arm}: {'MATCH'if detected else 'NO MATCH / best overlap'}\nP{p['primary_prediction_id']:03d}  score {p['confidence']:.4f}  ref IoU {r['reference_iou']:.4f}",fontsize=10,color=c)
    for slot in range(2):
        ax=fig.add_subplot(grid[1,slot]);truth=gold['keypoints'][slot]
        if truth[2]!=2:
            ax.axis('off');ax.text(.05,.65,('LEFT'if slot==0 else 'RIGHT')+' physical corner unavailable\nNo reference point or error is invented.',fontsize=12,transform=ax.transAxes)
            continue
        bounds=[max(0,truth[0]-16),max(0,truth[1]-16),min(1280,truth[0]+16),min(720,truth[1]+16)]
        image_axis(ax,bounds);ax.add_patch(Circle(truth[:2],5,fill=False,color=REF,ls=':',lw=1.4,zorder=5));point(ax,truth,REF,'x',80)
        desc=[]
        for arm in ARMS:
            r=record['arms'][arm];c=COLORS[arm]
            if not r['display_as_target']:
                desc.append(arm+': no local returned hypothesis')
                continue
            for key,marker,size,fill in [('original','o',65,False),('averaged','s',40,True)]:point(ax,r[key]['keypoints'][slot],c,marker,size,fill)
            if r['reflected_partner']:point(ax,r['reflected_partner']['keypoints'][slot],c,'^',55,False)
            ax.annotate('',xy=r['averaged']['keypoints'][slot][:2],xytext=truth[:2],arrowprops={'arrowstyle':'->','color':c,'lw':1.5},zorder=9)
            e=r['averaged_corner_errors'][slot];desc.append(f"{arm}: {e['distance']:.3f} px ({e['dx']:+.2f}, {e['dy']:+.2f})")
        ax.set_title(('Left'if slot==0 else 'Right')+' corner; dotted radius = 5 px\n'+'\n'.join(desc),fontsize=9)
    ax=fig.add_subplot(grid[1,2]);ax.axis('off')
    lines=[]
    for arm in ARMS:
        r=record['arms'][arm];lines+=[arm]
        if not r['display_as_target']:
            lines += ['  no target-localizing retained output', f"  max retained IoU {r['reference_iou']:.6f}", '  no matched corner error', '']
            continue
        state=r['case_states'];fmt=lambda v:'n/a'if v is None else f'{v:.4f}'
        lines+=['  max error original / averaged:',f"  {fmt(state['original']['maximum_corner_error_px'])} / {fmt(state['two_view']['maximum_corner_error_px'])} px",
                '  association: '+r['association']['status']]
        if r['reflected_partner']:
            a=r['association'];lines+=[f"  partner box IoU {a['box_iou']:.4f}; eligible {a['original_eligible_partners']}/{a['reflected_eligible_partners']}",
               '  partner nearest reference: '+r['reflected_nearest_references'][0]['reference_id']]
        lines+=['']
    lines+=['Only returned, score-filtered outputs exist.', 'No below-cutoff candidate or native-NMS', 'causal diagnosis is asserted.', '', 'Averaging retains original boxes/scores.', 'Unavailable corners have no error target.']
    ax.text(0,1,'\n'.join(lines),va='top',fontsize=9.3,family='monospace')
    fig.text(.045,.045,'Source image SHA256 '+image_map[image]['sha256'],fontsize=8)
    fig.text(.045,.022,'Original photographic raster, nearest-neighbour display; no annotation changes. Reflected predictions are mapped back with x = 1280 - x\'.',fontsize=8)
    filename=panels/(image+f'-R{number:03d}.png');fig.savefig(filename,dpi=125);plt.close(fig)
    record['panel']={'path':str(filename),'sha256':sha(filename.read_bytes()),'dimensions':list(Image.open(filename).size)}
    all_results.append(record)
out={'schema':'r76-focused-case-panel-data-v1','status':'awaiting_visual_review','cases':all_results,
     'limits':['No raw pre-confidence/pre-native-NMS candidate pool was returned. Score crossing and native suppression causation cannot be established.',
               'Reference labels remain frozen. Nearest-reference overlap is descriptive; it is not an inference-time identity test.',
               'The seven selected switches are a retrospective, threshold-selected case review and are not an unbiased estimate of all corner errors.'],
     'panel_builder_sha256':sha(Path(__file__).read_bytes())}
(BASE/'case-data.json').write_text(json.dumps(out,indent=2)+'\n')
for r in all_results:
    print(r['case'],r['kind'])
    for a in ARMS:
        q=r['arms'][a];print(' ',a,'p',q['original']['confidence'],'IoU',q['reference_iou'],'states',q['case_states']['original']['maximum_corner_error_px'],q['case_states']['two_view']['maximum_corner_error_px'],'bbox',q['original']['bbox_xyxy'],'partner',q['reflected_nearest_references'])

from pathlib import Path
from PIL import Image
import numpy as np,json,hashlib,datetime
root=Path('/workspace/scratch/bcf185354db3/dl-r114')
out=Path('/workspace/scratch/bcf185354db3/analysis-r116/independent-annotation')
regs=json.loads((out/'screenshot-registration.json').read_text())
configs=[
('478284.jpg','green','new_000053/R022',[(375,165,405,211),(704,192,735,213),(430,145,700,165),(440,212,695,232)]),
('478284.jpg','purple','new_000053/R001',[(402,235,431,402),(1220,235,1255,402),(450,164,1200,194),(450,425,1200,454)]),
('478285.jpg','cyan','new_000088/R050',[(435,240,466,345),(1011,240,1043,345),(480,205,992,239),(480,354,829,385)]),
('478285.jpg','purple','new_000088/R051',[(833,391,862,484),(992,391,1022,484),(870,357,987,387),(870,486,987,517)])]
marks=[]
for fn,col,ref,bands in configs:
 arr=np.array(Image.open('/workspace/scratch/bcf185354db3/upload/'+fn)).astype(float)
 r,g,b=arr.transpose(2,0,1)
 masks={'purple':(b-g>30)&(r-g>25)&(b-r>-10),'green':(g-r>20)&(g-b>20),'cyan':(g-r>25)&(b-r>25)&(abs(g-b)<45)}
 sides=[]
 for k,(x0,y0,x1,y1) in enumerate(bands):
  yy,xx=np.where(masks[col][y0:y1,x0:x1]); v=xx+x0 if k<2 else yy+y0
  sides.append({'center':float(np.median(v)),'color_support_min_max':[float(v.min()),float(v.max())]})
 reg=next(v for v in regs if v['file']==fn)
 sx,sy,tx,ty=reg['sx_sy_tx_ty'];cx,cy=reg['source_crop'][:2]
 native=[(sides[0]['center']-tx)/sx+cx,(sides[2]['center']-ty)/sy+cy,(sides[1]['center']-tx)/sx+cx,(sides[3]['center']-ty)/sy+cy]
 halfwidth=[(v['color_support_min_max'][1]-v['color_support_min_max'][0])/2/(sx if k<2 else sy) for k,v in enumerate(sides)]
 marks.append({'file':fn,'color':col,'existing_reference':ref,'screenshot_sides_left_right_top_bottom':sides,'native_centerline_box_xyxy':native,'native_stroke_halfwidth_left_right_top_bottom':halfwidth,'stroke_mapping_is_not_physical_edge_measurement':True})
print(json.dumps(marks,indent=2))
rec=[]
for image,ids in [('new_000053',[1,22]),('new_000088',[50,51])]:
 path=root/'data/reviews/fronts-2026-12-03-r111/labels'/f'{image}.txt'
 lines=path.read_text().splitlines()
 for idx in ids:
  row=list(map(float,lines[idx-1].split()));_,x,y,w,h,lx,ly,lv,rx,ry,rv=row
  rec.append({'reference_id':f'{image}/R{idx:03d}','old_box_xyxy':[(x-w/2)*1280,(y-h/2)*720,(x+w/2)*1280,(y+h/2)*720], 'known_and_unknown_corner_slots':[[lx*1280,ly*720,int(lv)],[rx*1280,ry*720,int(rv)]],'label_file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'original_yolo_row':lines[idx-1]})
proposals={
'new_000053/R001':{'changed_fields':{'xmax':752},'reason':'Purple right side maps to about752; original visible right-front material extends beyond the retained known lower-right corner749.13. Preserve xmin640/ymin0/ymax40: the top is clipped and the remaining small stroke displacements do not establish clearer extrema.','uncertainty':'Rim/front ownership at the top edge is blurred; do not literally trim to marker ymin≈4. Right-edge nominal752 is an approximate pixel-scale choice, suitable for ±2px sensitivity.'},
'new_000053/R022':{'changed_fields':{},'reason':'Green identifies the already-existing top wedge. The blurred left/rack transition and fading right/frame intersection do not independently justify replacing its boundaries with the thick marker.','uncertainty':'Green centerline maps near[637,0,683,10], but it is not an exact boundary trace. Preserve existing[639,0,686,10] pending physical-edge adjudication.'},
'new_000088/R050':{'changed_fields':{'ymax':455.5},'reason':'Cyan lower side follows the upper front/lower front separation, whereas old461.37 extends into lower R051. New bottom retains observed right lower corner455.2. Preserve other old sides.','uncertainty':'Blurred seam;455.5 is nominal, not half-pixel physical certainty. Check ±2px or a constrained corner-preserving side perturbation explicitly.'},
'new_000088/R051':{'changed_fields':{'xmin':808,'ymin':455.5},'reason':'Purple encloses the already-existing lower sliver beneath R050. Visible material begins right of the gripper near808 and below the shared front boundary near455.5; old802/451.99 includes upper/occluder region. Preserve xmax830.5/ymax475 and known right corner829.27,474.11.','uncertainty':'Occluding edge is sloped and blurred. Axis-aligned box is an envelope; these marks do not imply a segmentation target or new object.'}}
for r in rec:
 r.update(proposals[r['reference_id']]); r['proposed_box_xyxy']=r['old_box_xyxy'].copy()
 for k,v in r['changed_fields'].items():r['proposed_box_xyxy'][['xmin','ymin','xmax','ymax'].index(k)]=v
 for x,y,v in r['known_and_unknown_corner_slots']:
  if v:assert r['proposed_box_xyxy'][0]-1e-4<=x<=r['proposed_box_xyxy'][2]+1e-4 and r['proposed_box_xyxy'][1]-1e-4<=y<=r['proposed_box_xyxy'][3]+1e-4
payload={'schema':'independent-marked-front-review-r116-v1','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'base_commit':'61070af53b768fdc22325a7b978dce2f73429702','frozen_before_any_rescoring':True,'instance_additions':0,'instance_deletions':0,'corner_token_changes':0,'scope':'Read-only independent annotation recommendation; no repository or labels changed. Not a blinded review: prior IDs and context were known.','registration':regs,'geometry_mapping':'bbox/source point coordinates = (screenshot_coordinate-translation)/scale+crop_origin. Registration intensity interpolation uses an extra -0.5 pixel to index source pixel centers; do not apply that offset to bbox geometry.','marks':marks,'recommendations':rec,'source_image_sha256':{x:hashlib.sha256(Path('/workspace/scratch/f0caf40aa0bb/dl/data/images/val',x+'.png').read_bytes()).hexdigest() for x in ['new_000053','new_000088']},'interpretation':'R115 shows only the maximum-IoU comparison reference, not all labels; that hides existing R022 and R051 and can create a false impression of omissions. Native screenshot crops are originals, not synthesized or enhanced.'}
(out/'independent-review.json').write_text(json.dumps(payload,indent=2)+'\n')

from pathlib import Path
from collections import defaultdict
import gzip
import hashlib
import json
import math
import time

ROOT=Path(__file__).resolve().parent
R74=ROOT.parent/'r74-execution/work/results'

def read(path):
    data=path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix=='.gz' else data)

def write(name,data):
    payload=(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    path=ROOT/name
    if path.suffix=='.gz': payload=gzip.compress(payload,mtime=0)
    path.write_bytes(payload)

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def stats(values):
    a=sorted(float(v) for v in values if v is not None)
    if not a:return {'n':0,'mean':None,'median':None,'min':None,'max':None}
    n=len(a)
    return {'n':n,'mean':math.fsum(a)/n,'median':(a[(n-1)//2]+a[n//2])/2,'min':a[0],'max':a[-1]}

def metrics(gradient,error,known_side=None):
    en=math.sqrt(math.fsum(e*e for e in error));gn=math.sqrt(math.fsum(g*g for g in gradient))
    result={'gradient_l2':gn,'corrective_projection':math.fsum(g*e for g,e in zip(gradient,error))/en if en else 0.,
        'nearly_aligned_edge_abs_gradient_sum':math.fsum(abs(g) for g,e in zip(gradient,error) if abs(e)<=1.),
        'nearly_aligned_nonzero_edges':sum(0<abs(e)<=1 for e in error),
        'negative_edge_corrections':sum(g*e<0 for g,e in zip(gradient,error))}
    if known_side:
        k,o=(0,2) if known_side=='left' else (2,0)
        result.update(known_side_corrective_projection=gradient[k]*(1 if error[k]>0 else -1 if error[k]<0 else 0),
          opposite_side_corrective_projection=gradient[o]*(1 if error[o]>0 else -1 if error[o]<0 else 0),
          known_side_abs_error_px=abs(error[k]),opposite_side_abs_error_px=abs(error[o]),
          opposite_side_horizontal_gradient_share=abs(gradient[o])/(abs(gradient[0])+abs(gradient[2])) if abs(gradient[0])+abs(gradient[2]) else None)
    return result

def summarize(rows):
    result={'anchors':len(rows),'photographs':len({r['image_id'] for r in rows}),
      'reference_targets':len({r['target_id'] for r in rows if r['target_id'] is not None})}
    names=['weighted_loss','gradient_l2','corrective_projection','nearly_aligned_edge_abs_gradient_sum',
      'known_side_corrective_projection','opposite_side_corrective_projection','opposite_side_horizontal_gradient_share']
    for arm in ('native','l1x4'):
        result[arm]={k:stats(r[arm].get(k) for r in rows) for k in names}
        result[arm]['negative_corrective_projection_anchors']=sum(r[arm].get('corrective_projection',0)<0 for r in rows if r[arm].get('corrective_projection') is not None)
        result[arm]['negative_edge_corrections']=sum(r[arm].get('negative_edge_corrections',0) for r in rows)
    result['opposite_side_projection_increased_anchors']=sum(r['l1x4'].get('opposite_side_corrective_projection',0)>r['native'].get('opposite_side_corrective_projection',0) for r in rows)
    return result

def group_summary(rows):
    groups={'all':summarize(rows)}
    for k in (0,1,2):groups['known_'+str(k)]=summarize([r for r in rows if r['known_corners']==k])
    groups['one_known_opposite_error_larger']=summarize([r for r in rows if r['known_corners']==1 and r['native']['opposite_side_abs_error_px']>r['native']['known_side_abs_error_px']])
    return groups

def target_summary(rows):
    groups=defaultdict(list)
    for row in rows:groups[row['target_id']].append(row)
    results=[]
    for identity,items in groups.items():
        e=[v for item in items for v in item['edge_error_px']]
        row={'target_id':identity,'image_id':items[0]['image_id'],'known_corners':items[0]['known_corners']}
        for arm in ('native','l1x4'):
            g=[v for item in items for v in item[arm]['gradient_xyxy_input_px']]
            row[arm]=metrics(g,e)
            row[arm]['weighted_loss']=math.fsum(r[arm]['weighted_loss'] for r in items)
            if row['known_corners']==1:
                for name in ('known_side_corrective_projection','opposite_side_corrective_projection'):
                    row[arm][name]=math.fsum(r[arm][name] for r in items)
        results.append(row)
    return {'all':summarize(results),**{'known_'+str(k):summarize([r for r in results if r['known_corners']==k]) for k in (0,1,2)}}

def main():
    protocol={'schema':'r75-l1-feasibility-v1','created_unix':time.time(),
      'type':'retrospective cached-gradient follow-up selected after R74; not part of its frozen protocol',
      'arm':'native CIoU gain7.5 unchanged; existing normalized-L1 gain1.5 ->6.0 (one fixed4x candidate)',
      'formula':'native_gradient + 3*cached_weighted_L1_gradient; native_loss + 3*1.5*q/Z*normalized_L1',
      'weights':'native detached owner q/max(sum(q),1), exact R74 input dimensions',
      'training_first':True,'development_coefficient_tuning':False,'model_forwards':0,'optimizer_updates':0,
      'new_model_parameters':0,'scope':'conditional one-image one2many box coordinate objective',
      'near_aligned_edge_px':1.0,'script_sha256':digest(Path(__file__)),
      'inputs':{str(p.relative_to(R74)):digest(p) for p in [R74/'box-gradients/assigned-gradients.json.gz',R74/'assigned-boxes.json.gz',R74/'case-anchors.json.gz']},
      'limitations':['Changed coordinate gradients do not establish improved learning or recognition.',
        'L1 supplies equal magnitude for any nonzero error on the same coordinate axis, including near-aligned edges.',
        'Cached assignments and weights stay fixed; historical augmented training and model-parameter gradients are not reconstructed.',
        'No confidence, matching, native suppression, pose loss or inference output is changed.']}
    assert not (ROOT/'protocol.json').exists(),'Preserve previous run; use fresh directory.'
    write('protocol.json',protocol)
    rows=read(R74/'box-gradients/assigned-gradients.json.gz')['rows']
    primitives=read(R74/'assigned-boxes.json.gz')
    assert len(rows)==len(primitives)==44086
    lookup={};all_results=[]
    for split in ('training','development'):
        transformed=[]
        for source,primitive in zip(rows,primitives):
            if source['split']!=split:continue
            assert source['anchor_index']==primitive['anchor_index'] and source['image_id']==primitive['image_id']
            errors=source['edge_error_px'];hw=primitive['input_hw'];dimensions=[hw[1],hw[0],hw[1],hw[0]]
            expected=[1.5*source['q']/source['target_scores_sum']*(1 if e>0 else -1 if e<0 else 0)/(4*d) for e,d in zip(errors,dimensions)]
            l1=source['weighted_component_gradients_xyxy']['l1']
            assert all(math.isclose(a,b,abs_tol=1e-15,rel_tol=1e-12) for a,b in zip(expected,l1))
            gradient=[a+3*b for a,b in zip(source['native']['gradient_xyxy_input_px'],l1)]
            row={k:source[k] for k in ('split','image_id','target_id','anchor_index','known_corners','known_corner_side','q','target_scores_sum','p','edge_error_px')}
            row['native']={**source['native'],**metrics(source['native']['gradient_xyxy_input_px'],errors,source['known_corner_side'])}
            row['l1x4']={**metrics(gradient,errors,source['known_corner_side']),'gradient_xyxy_input_px':gradient,
              'weighted_loss':source['native']['weighted_loss']+3*1.5*source['q']/source['target_scores_sum']*source['normalized_l1']}
            transformed.append(row);lookup[split,source['image_id'],source['anchor_index']]=row
        result={'split':split,'groups':group_summary(transformed),'per_target_groups':target_summary(transformed)}
        write(split+'-summary.json',result)
        write(split+'-gradients.json.gz',{'rows':transformed})
        all_results.extend(transformed)
        print(split,json.dumps(result['groups']['known_1']),flush=True)
    cases=read(R74/'case-anchors.json.gz');case_output=[]
    for source in cases:
        row={k:source[k] for k in ('split','image_id','case_kind','case_id','anchor_role','anchor_index','owner_target_id','q','p')}
        row['target_id']=source['descriptive_reference_id'];row['known_corners']=source['descriptive_known_corners']
        owner=lookup.get(('development',source['image_id'],source['anchor_index']))
        reference=source['descriptive_reference_bbox_xyxy_input_px']
        for arm in ('native','l1x4'):
            g=owner[arm]['gradient_xyxy_input_px'] if owner else [0.]*4
            error=[a-b for a,b in zip(source['pred_bbox_xyxy_input_px'],reference)] if reference is not None else None
            row[arm]={'gradient_xyxy_input_px':g,'weighted_loss':owner[arm]['weighted_loss'] if owner else 0.,
              **(metrics(g,error,source['descriptive_known_corner_side']) if error is not None else {'corrective_projection':None})}
        case_output.append(row)
    write('case-gradients.json.gz',{'rows':case_output})
    write('case-summary.json',{'groups':{kind:{role:summarize([r for r in case_output if r['case_kind']==kind and r['anchor_role']==role]) for role in sorted({r['anchor_role'] for r in case_output if r['case_kind']==kind})} for kind in ('miss','unmatched')}})
    write('receipt.json',{'status':'completed','protocol_sha256':digest(ROOT/'protocol.json'),'script_sha256':digest(Path(__file__)),
      'assigned_anchors':len(all_results),'training_anchors':37543,'development_anchors':6543,'case_roles':len(case_output),
      'normalized_L1_gradient_checks':len(all_results),'coefficient_candidates':1,'model_forwards':0,'optimizer_updates':0,
      'outputs':{p.name:{'sha256':digest(p),'bytes':p.stat().st_size} for p in ROOT.iterdir() if p.is_file() and p.name not in ('analyze.py','receipt.json')}})

if __name__=='__main__':main()

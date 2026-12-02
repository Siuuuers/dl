#!/usr/bin/env python3
"""Independent scalar/Fraction R108 duplicate audit, without project imports."""
import argparse
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import sys

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo',type=Path,required=True)
parser.add_argument('--return-root',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
repo=args.repo;ret=args.return_root;e=repo/'docs/thesis/evidence/prior-methods-r108'
def read(path):
    data=path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix=='.gz' else data)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def assert_close(value,want):
    assert abs(value-want)<=1e-12,(value,want)
    return abs(value-want)
def area(b):return max(b[2]-b[0],0)*max(b[3]-b[1],0)
def iou(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]);h=min(a[3],b[3])-max(a[1],b[1])
    if w<=0 or h<=0:return 0.0
    intersection=w*h;denominator=area(a)+area(b)-intersection
    return intersection/denominator if denominator>0 else 0.0
def exact_iou(a,b):
    # Float comparisons identify disjoint intervals exactly; overlapping areas
    # are then computed as exact rational values of the saved binary64 inputs.
    if min(a[2],b[2])<=max(a[0],b[0]) or min(a[3],b[3])<=max(a[1],b[1]):return Fraction(0)
    af=tuple(Fraction(x) for x in a);bf=tuple(Fraction(x) for x in b)
    intersection=(min(af[2],bf[2])-max(af[0],bf[0]))*(min(af[3],bf[3])-max(af[1],bf[1]))
    denominator=area(af)+area(bf)-intersection
    return intersection/denominator if denominator>0 else Fraction(0)
def corner_accepted(point):
    x,y,c=point
    return all(math.isfinite(z) for z in point) and 0<=x<=1280 and 0<=y<=720 and c>=0.5
def overlap_bin(x):
    if x==0:return 'zero'
    if x<0.1:return 'above_0_below_0.10'
    if x<0.25:return '0.10_inclusive_to_0.25_exclusive'
    if x<0.5:return '0.25_inclusive_to_0.50_exclusive'
    return 'at_least_0.50'

protocol=read(e/'duplicate-pairs-protocol.json'); result=read(e/'duplicate-pairs-results.json'); validation=read(e/'duplicate-pairs-validation.json')
assert sha(repo/'scripts/audit_duplicate_pairs_r108.py')==protocol['runner_sha256']==validation['runner_sha256']==result['runner_sha256']
assert sha(e/'duplicate-pairs-protocol.json')==validation['protocol_sha256']==result['protocol_sha256']
for fn,expected in validation['outputs'].items():assert sha(e/fn)==expected
for logical,expected in protocol['inputs'].items():
    origin,relative=logical.split('/',1);path=(repo if origin=='repo' else ret)/relative
    assert {'sha256':sha(path),'bytes':path.stat().st_size}==expected,(logical,expected)
details=read(ret/'evaluation/details.json.gz');manifest=read(ret/'references/r102/manifest.json')
ledger=read(repo/'docs/thesis/evidence/initialization-return-r105/cases-extra-ledger.json')
labels={}
for image,meta in manifest['files'].items():
    rows=[]
    for line in (ret/'references/r102'/meta['path']).read_text().splitlines():
        if not line.strip():continue
        f=list(map(float,line.split()));assert len(f)==11
        # Scale centers and extents separately, an independent scalar expression.
        cx,cy,w,h=f[1]*1280,f[2]*720,f[3]*1280,f[4]*720
        rows.append({'class_id':int(f[0]),'bbox_xyxy':[cx-w/2,cy-h/2,cx+w/2,cy+h/2],
                     'keypoints':[[f[5]*1280,f[6]*720,int(f[7])],[f[8]*1280,f[9]*720,int(f[10])]]})
    labels[image]=rows
assert len(labels)==20 and sum(map(len,labels.values()))==658
out={'status':'passed','method':'Independent standard-library scalar geometry with exact Fraction IoU comparisons on saved prediction coordinates; source matching retained, not rerun.','source_identity_checks':len(protocol['inputs']),'original_pixels_used':False,'by_role':{}}
pair_total=extra_overlap_total=0;max_pair_error=max_ref_error=0.0;verified_points=0
for role in ('reference','candidate'):
    saved=details['references']['r102'][role]['one2one'];preds=details['predictions'][role]['one2one'];anchors=details['final_anchor_ids'][role]['one2one'];expected=result['by_role'][role]
    cases={r['reference_id']:r for r in saved['cases']};assert len(cases)==658
    matched={(r['image'],r['prediction_index']) for r in cases.values() if r['detected']}
    assert len(matched)==sum(r['detected'] for r in cases.values())
    unmatched={(r['image'],r['prediction_index']):r for r in saved['unmatched']}
    all_ids={(image,j) for image,records in preds.items() for j in range(len(records))}
    assert matched.isdisjoint(unmatched) and matched|unmatched.keys()==all_ids
    selected_ledger={(r['image'],r['prediction_index']):r for r in ledger if r['role']==role and r['head']=='one2one'}
    assert selected_ledger.keys()==unmatched.keys()
    maxima=[];pair_count=0;invalid=[];minimum_confidence=1.0
    for image in sorted(preds):
        records=preds[image];assert len(records)==len(anchors[image])
        for j,p in enumerate(records):
            b=p['bbox_xyxy'];c=p['confidence']
            assert len(b)==4 and all(math.isfinite(v) for v in b)
            assert 0<=b[0]<=b[2]<=1280 and 0<=b[1]<=b[3]<=720
            assert math.isfinite(c) and 0.25<c<=1.0
            minimum_confidence=min(minimum_confidence,c)
            assert len(p['keypoints'])==2
            for point in p['keypoints']:
                assert len(point)==3 and all(math.isfinite(v) for v in point)
                assert 0<=point[0]<=1280 and 0<=point[1]<=720 and 0<=point[2]<=1
                verified_points+=1
            if area(b)<=0:invalid.append({'image':image,'prediction_index':j,'anchor':anchors[image][j],'bbox':b,'confidence':c,'corner_acceptance':[corner_accepted(k) for k in p['keypoints']]})
        candidates=[]
        for i,j in combinations(range(len(records)),2):
            if records[i]['class_id']!=records[j]['class_id']:continue
            a,b=records[i]['bbox_xyxy'],records[j]['bbox_xyxy']
            exact=exact_iou(a,b);nominal=iou(a,b)
            assert exact<=Fraction(1,2) and nominal<=0.5
            max_pair_error=max(max_pair_error,abs(float(exact)-nominal));candidates.append((nominal,i,j))
        audit=next(r for r in expected['retained_pair_audit'] if r['image']==image)
        assert len(candidates)==audit['same_class_unordered_pairs'];pair_count+=len(candidates)
        if candidates:
            value,i,j=max(candidates,key=lambda r:r[0])
            assert_close(value,audit['maximum_pair_iou'])
            assert {'first_prediction_index':i,'first_anchor':anchors[image][i],'second_prediction_index':j,'second_anchor':anchors[image][j]}==audit['maximum_pair']
            maxima.append(value)
        else:assert audit['maximum_pair_iou'] is None and audit['maximum_pair'] is None
    bins=Counter();duplicate_pairs=[];other_count=0;extra_invalid=0
    for key,extra in unmatched.items():
        image,j=key;pred=preds[image][j];row=selected_ledger[key]
        assert pred==extra['prediction']==row['prediction'] and anchors[image][j]==row['anchor']==extra['anchor']
        overlaps=[iou(pred['bbox_xyxy'],r['bbox_xyxy']) if r['class_id']==pred['class_id'] else 0.0 for r in labels[image]]
        extra_overlap_total+=len(overlaps);highest=max(overlaps,default=0.0)
        max_ref_error=max(max_ref_error,assert_close(highest,row['maximum_reference_iou']))
        owners=[f'{image}/R{k+1:03d}' for k,v in enumerate(overlaps) if v>=0.5 and cases[f'{image}/R{k+1:03d}']['detected']]
        assert owners==row['duplicate_owners']
        assert (area(pred['bbox_xyxy'])<=0)==row['invalid_nonpositive_area']
        if not owners:
            assert extra['category']==row['category']=='other';other_count+=1;bins[overlap_bin(highest)]+=1;extra_invalid+=int(area(pred['bbox_xyxy'])<=0)
            rr=next(x for x in expected['other_extras'] if x['image']==image and x['prediction_index']==j)
            assert_close(highest,rr['maximum_reference_iou_recomputed']);assert rr['overlap_bin']==overlap_bin(highest)
        else:
            assert extra['category']==row['category']=='duplicate'
            for owner in owners:
                case=cases[owner];m=preds[image][case['prediction_index']];ref=labels[image][case['reference_index']]
                want=next(x for x in expected['duplicate_owner_pairs'] if x['reference_id']==owner and x['duplicate_prediction_index']==j)
                pair=iou(pred['bbox_xyxy'],m['bbox_xyxy']);duplicate_to_ref=overlaps[case['reference_index']];matched_to_ref=iou(m['bbox_xyxy'],ref['bbox_xyxy'])
                for v,k in ((pair,'mutual_prediction_iou'),(duplicate_to_ref,'duplicate_reference_iou'),(matched_to_ref,'matched_reference_iou')):max_ref_error=max(max_ref_error,assert_close(v,want[k]))
                assert want['matched_anchor']==anchors[image][case['prediction_index']]==case['anchor']
                assert duplicate_to_ref>=0.5 and matched_to_ref>=0.5 and pair<0.5
                corners=[]
                for slot in (0,1):
                    p0,p1=pred['keypoints'][slot],m['keypoints'][slot]
                    distance=math.sqrt((p0[0]-p1[0])**2+(p0[1]-p1[1])**2)
                    assert_close(distance,want['corners'][slot]['distance_px'])
                    assert corner_accepted(p0)==want['corners'][slot]['duplicate_accepted_under_existing_corner_rule']
                    assert corner_accepted(p1)==want['corners'][slot]['matched_accepted_under_existing_corner_rule']
                    assert ref['keypoints'][slot]==want['corners'][slot]['reference_point']
                    corners.append({'slot':slot,'distance':distance,'duplicate_confidence':p0[2],'matched_confidence':p1[2],'both_accepted':corner_accepted(p0) and corner_accepted(p1),'reference_known':ref['keypoints'][slot][2]>0})
                assert sum(c['reference_known'] for c in corners)==1
                assert not all(c['both_accepted'] for c in corners)
                assert not all(c['distance']<=5 for c in corners)
                duplicate_pairs.append({'reference_id':owner,'duplicate_anchor':anchors[image][j],'matched_anchor':case['anchor'],'duplicate_reference_iou':duplicate_to_ref,'matched_reference_iou':matched_to_ref,'mutual_iou':pair,'corners':corners})
    duplicates=sum(bool(v['duplicate_owners']) for v in selected_ledger.values())
    assert duplicates==expected['duplicate_outputs'] and other_count==expected['other_extra_count']
    assert dict(bins)==expected['other_extra_overlap_bins'] and extra_invalid==expected['other_extra_nonpositive_area']
    assert pair_count==expected['same_class_retained_pair_count'];pair_total+=pair_count
    assert len(all_ids)==expected['retained_predictions'] and len(matched)==expected['matched_fronts']
    out['by_role'][role]={'outputs':len(all_ids),'matched':len(matched),'misses':658-len(matched),'duplicates':duplicates,'duplicate_pairs':duplicate_pairs,'other_extras':other_count,'other_overlap_bins':dict(bins),'nonpositive_area_outputs':invalid,'same_class_pairs':pair_count,'maximum_pair_iou':max(maxima),'minimum_retained_detection_confidence':minimum_confidence}
assert pair_total==30785==validation['same_class_retained_pair_float64_decimal_comparisons']
assert extra_overlap_total==2466==validation['other_and_duplicate_extra_reference_overlap_comparisons']
generic_cases={c['reference_id']:c for c in details['references']['r102']['candidate']['one2one']['cases']}
assert all(generic_cases[p['reference_id']]['detected'] for p in out['by_role']['reference']['duplicate_pairs'])
out.update(same_class_pair_exact_rational_checks=pair_total,extra_reference_overlap_checks=extra_overlap_total,prediction_corner_coordinates_and_confidences_verified=verified_points,maximum_scalar_vs_exact_pair_iou_error=max_pair_error,maximum_reference_overlap_discrepancy=max_ref_error,both_supplied_duplicate_owners_detected_in_generic=True,script_sha256=sha(Path(__file__)),model_loads=0,model_forwards=0,backward_calls=0,optimizer_updates=0,recognition_evaluations=0,production_runner_imported=False)
out['limits']=['Existing matching and references are retained; this review does not re-estimate physical object ownership.','Both duplicate references have one unknown corner; predicted confidence or agreement cannot recover its physical truth.','Low reference overlap does not certify true background.','No proposed suppression treatment, candidate ranking, label change or original-pixel judgment was performed.']
args.output.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='by_role'},indent=2))

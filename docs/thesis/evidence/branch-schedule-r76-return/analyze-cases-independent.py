#!/usr/bin/env python3
"""Bound, exploratory case interpretation following independent outcome replay."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
from zipfile import ZipFile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--replay',type=Path,required=True)
    parser.add_argument('--verifier',type=Path,required=True)
    args=parser.parse_args()
    spec=importlib.util.spec_from_file_location('independent_replay',args.verifier)
    v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
    ev=args.evidence.resolve();out=args.replay.resolve()
    receipt=v.read(out/'receipt.json')
    assert receipt['status']=='passed' and v.sha(args.verifier)==receipt['verifier_sha256']
    for name,expected in receipt['outputs_sha256'].items():assert v.sha(out/name)==expected
    summary=v.read(out/'summary.json');changed=v.read(out/'primary-changed-cases.json')
    cases=v.read(out/'reconstructed-reference-cases.json.gz')
    raw=v.read(ev/'native-predictions.json.gz');pred=v.read(ev/'predictions.json.gz');plan=v.read(ev/'plan.json')
    refs={}
    with ZipFile(ev/'inputs/training-labels-pr158.zip') as z:
        for name,descriptor in plan['references'].items():
            refs[name]={identity:v.labels(z.read('source/'+row['path'])) for identity,row in descriptor['labels'].items()}
    base=ev/'source/data/reviews/fronts-2026-11-29-r73';manifest=v.read(base/'manifest.json')
    refs['r73']={identity:v.labels((base/row['path']).read_bytes()) for identity,row in manifest['files'].items()}
    pair_changes=[];recoveries=[]
    for row in changed['two_view']:
        if row['five_pixel_change']!='unchanged':
            item={'id':row['id'],'change':row['five_pixel_change'],
                'cross_arm_box_iou':row['matched_boxes_cross_arm_iou'],
                'cross_arm_boxes_mutual_best':row['matched_boxes_mutual_best_across_arms'],
                'endpoint_coordinate_movement_px':row['endpoint_movement_px']}
            for arm in v.ARMS:
                d=row[arm];target=d['reference']['keypoints']
                assert d['detected'] and d['known_corners']==2 and all(v.usable(k) for k in d['prediction']['keypoints'])
                link=d['association']
                assert link['status']=='averaged' and link['original_eligible_partners']==link['reflected_eligible_partners']==1
                item[arm]={'averaged_maximum_error_px':d['maximum_corner_error_px'],
                    'known_corner_errors_px':d['known_corner_errors_px'],'box_iou_to_reference':d['matched_box_iou'],
                    'box_score':d['prediction']['confidence'],'endpoint_scores':[p[2] for p in d['prediction']['keypoints']]}
                for key,label in [('original_prediction','original_maximum_error_px'),('reflected_prediction','reflected_maximum_error_px')]:
                    p=d[key]
                    item[arm][label]=max(math.hypot(a[0]-b[0],a[1]-b[1]) for a,b in zip(p['keypoints'],target))
            pair_changes.append(item)
        if row['detection_change']=='gain':
            d=row['constant_many'];target=d['reference'];identity=d['image']
            item={'id':row['id'],'known_corner_count':d['known_corners'],
                'candidate_box_iou':d['matched_box_iou'],'candidate_box_score':d['prediction']['confidence'],
                'candidate_known_corner_errors_px':d['known_corner_errors_px'],
                'candidate_association_status':d['association']['status'],
                'candidate_endpoints_accepted':[v.usable(p) for p in d['prediction']['keypoints']],
                'highest_overlap_native_records':{}}
            for arm in v.ARMS:
                item['highest_overlap_native_records'][arm]={}
                for view in ('original','reflected'):
                    values=raw[arm][view][identity]
                    values=v.reflect(values) if view=='reflected' else values
                    j=max(range(len(values)),key=lambda i:(v.iou(values[i],target),-i))
                    item['highest_overlap_native_records'][arm][view]={'native_index':j,'iou':v.iou(values[j],target),
                        'confidence':values[j]['confidence'],'bbox_xyxy':values[j]['bbox_xyxy']}
            recoveries.append(item)
    assert len(pair_changes)==7 and sum(r['change']=='loss' for r in pair_changes)==5
    assert len(recoveries)==2 and sorted(r['known_corner_count'] for r in recoveries)==[0,1]
    boundary={'id':'new_000090/R039','known_corner_availability_unchanged':True,'references':{}}
    for reference in ['r50','r73']:
        target=refs[reference]['new_000090'][38]
        item={'reference_box_xyxy':target['bbox_xyxy'],'reference_keypoints':target['keypoints'],'arms':{}}
        for arm in v.ARMS:
            values=pred[arm]['two_view']['new_000090']
            index=max(range(len(values)),key=lambda j:(v.iou(values[j],target),-j));p=values[index]
            state=next(c for c in cases[reference][arm]['two_view'] if c['image']=='new_000090' and c['reference_index']==38)
            item['arms'][arm]={'detected':state['detected'],'highest_overlap_prediction_index':index,
                'highest_overlap_prediction_id':p['primary_prediction_id'],'box_iou':v.iou(p,target),
                'prediction_box_xyxy':p['bbox_xyxy'],'confidence':p['confidence'],
                'known_corner_errors_px':[math.hypot(a[0]-b[0],a[1]-b[1]) if b[2]==2 and v.usable(a) else None for a,b in zip(p['keypoints'],target['keypoints'])]}
        boundary['references'][reference]=item
    assert boundary['references']['r50']['reference_keypoints']==boundary['references']['r73']['reference_keypoints']
    assert boundary['references']['r50']['arms']['constant_many']['detected'] and not boundary['references']['r73']['arms']['constant_many']['detected']
    record={'schema':'branch-schedule-r76-exploratory-case-interpretation-v1','status':'passed',
        'primary_two_view_pair_changes':pair_changes,'primary_recoveries':recoveries,
        'corrected_visible_boundary_sensitivity':boundary,
        'continuous_pair_errors':summary['exploratory_primary_continuous_pair_errors'],
        'interpretation':[
            'All seven changed five-pixel cases retain matched boxes and accepted corner pairs in both arms. Their boxes are mutual-best cross-arm correspondences and each view association has exactly one eligible partner. The differences are coordinate changes on matched fronts, not missed boxes or unavailable-point accounting.',
            'The candidate improves mean maximum pair error by about 0.0084px while losing three net five-pixel successes. These continuous and thresholded outcomes measure different aspects of the same fixed cohort.',
            'The one-known-corner recovery has an accepted measured corner error of 8.6756px, within ten but outside five. The zero-known-corner recovery contributes detection evidence only, with no corner-location accuracy claim.',
            'Both recovered targets already have qualifying reflected native outputs from the control, but the established method keeps original-view detections. The return does not include decoded below-cutoff proposals, so the cause of the absent original-view boxes cannot be separated into confidence, native suppression or proposal geometry from these records alone.',
            'The older 654-front reference records one additional candidate gain at new_000090/R039. Its best box only exceeds IoU0.50 under the former right boundary620. The adopted right boundary615 gives IoU0.45235 and leaves it missed. This is scoring-reference sensitivity, not a newly demonstrated physical recovery.'
        ],
        'scope':'Post hoc interpretation of already verified cached development outputs. No fresh inference, retraining, threshold search or annotation change.',
        'inputs_sha256':{str(p):v.sha(p) for p in [args.verifier,out/'receipt.json',out/'summary.json',out/'primary-changed-cases.json',out/'reconstructed-reference-cases.json.gz',ev/'native-predictions.json.gz',ev/'predictions.json.gz',ev/'plan.json',ev/'inputs/training-labels-pr158.zip',base/'manifest.json']},
        'script_sha256':v.sha(Path(__file__))}
    v.save(out/'case-interpretation.json',record)
    print(json.dumps({'output':str(out/'case-interpretation.json'),'pair_changes':len(pair_changes),'recoveries':recoveries,
                      'boundary':boundary},indent=2))


if __name__=='__main__':main()

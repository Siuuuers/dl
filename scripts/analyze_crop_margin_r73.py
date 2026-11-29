#!/usr/bin/env python3
"""Compare one fixed 10%-per-side context rule with the completed R72 crops."""
import argparse
from copy import deepcopy
import csv
import gzip
import io
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
import analyze_targeted_crop_r72 as prior
from analyze_duplicate_audit_r66 import digest, encoded, need, read
from evaluate_pose import parse_pose_labels
from replay_partial_inclusion_r67 import matrix_row
from run_corner_average_r58 import report
from run_reference_matrix_r60 import verified_zip

PROTOCOL_PATH = 'docs/thesis/evidence/boundary-context-r73/crop-protocol.json'
ARCHIVE_PATH = 'docs/thesis/evidence/targeted-crop-r72/baomai-targeted-crop-r72-results.zip'
ARCHIVE_SHA = 'f3f3bf227d186f78277808a19cc0249113824d2728021dcb51c3d516d106d2a1'
ARCHIVE_BYTES = 3847775
REFERENCE_ROOT = 'data/reviews/fronts-2026-11-29-r73'
REFERENCE_MANIFEST_SHA = '34eac516fb6a989f143eca55db7bce9521d64cffe83d5d5da045f801dadede4c'
VARIANTS = ('baseline', 'corner_qualified_suppression', 'r72_context_confirmation', 'ten_percent_min256_confirmation')
REFERENCES = ('r67', 'r73')
SOURCES = ('analyze_crop_margin_r73.py', *prior.SOURCES)
RESULT_NAME = 'baomai-crop-margin-r73-results.zip'
CONTRACT = {
    'models': list(prior.ROLES),
    'checkpoint_sha256': prior.MODEL_HASHES,
    'comparison': 'one fixed crop-window change, with the same R72 predictions, groups, removal proposals, inference and confirmation rule',
    'baseline': 'reuse complete frozen R72 CPU full-image records without modification',
    'group_selection': 'reuse every R72 broad component containing a corner-qualified proposed deletion',
    'new_requested_square_side': 'ceil(max(256,1.2*group_union_width,1.2*group_union_height))',
    'meaning_of_10_percent': '10 percent of union width on each horizontal side and 10 percent of union height on each vertical side before square/minimum constraints',
    'position': 'cap each dimension at the photograph size and translate the centred window inside the photograph without reducing capped size',
    'expected_requested_groups': 9,
    'expected_changed_windows': 3,
    'expected_identical_windows_reused': 6,
    'changed_windows': [
        {'model': 'reviewed_labels', 'image': 'new_000009', 'group_id': 'G002', 'before': [618,0,927,309], 'after': [645,0,901,256]},
        {'model': 'reviewed_labels', 'image': 'new_000089', 'group_id': 'G001', 'before': [486,321,757,592], 'after': [493,328,749,584]},
        {'model': 'original_labels', 'image': 'new_000009', 'group_id': 'G004', 'before': [608,0,938,330], 'after': [645,0,901,256]},
    ],
    'runtime_controls': 'repeat the lexicographically first changed old window for each model and require exact R72 row and tensor equality before new-window inference',
    'recorded_crop_calls': 5,
    'new_window_crop_calls': 3,
    'old_window_control_calls': 2,
    'setup_warmups': 'two zero-image full-frame setup calls, one per frozen model, recorded separately',
    'input_size': 768,
    'reflection': False,
    'confidence_strictly_above': .25,
    'nms_iou': .70,
    'max_det': 300,
    'accepted_corner_confidence_inclusive': .50,
    'matching_iou_inclusive': .50,
    'artificial_edge_margin_pixels': 1.,
    'unclipped_point_validity': 'finite inside the half-open crop extent before mapping to photograph coordinates',
    'confirmation': prior.IMPLEMENTATION_CONTRACT['confirmation'],
    'output_action': 'approve only an existing R69 deletion and preserve each surviving full-image record and its order',
    'effective_cpu_intraop_threads': 8,
    'effective_cpu_interop_threads': 1,
    'runtime_packages': {'torch': '2.10.0+cpu', 'torchvision': '0.25.0+cpu', 'ultralytics': '8.4.182', 'numpy': '2.4.6', 'opencv-python': '5.0.0.93', 'Pillow': '13.0.0'},
    'references': list(REFERENCES),
    'reference_change': 'r73 changes only new_000090/R039 xmax from 620 to 615 and preserves its keypoints',
    'training': False, 'optimizer_updates': 0, 'label_mutations': False,
    'output_additions': False, 'coordinate_replacements': False,
    'threshold_search': False, 'automatic_promotion': False,
    'interpretation': 'The context window and object magnification change together at fixed input768. This is not a pure context-only or independent-generalization experiment.',
}


def protocol(root):
    data = (Path(root)/PROTOCOL_PATH).read_bytes()
    value = json.loads(data)
    need(value['contract'] == CONTRACT, 'R73 protocol and implementation differ')
    need(value['r72_archive'] == {'path': ARCHIVE_PATH, 'bytes': ARCHIVE_BYTES, 'sha256': ARCHIVE_SHA}, 'R72 archive binding differs')
    need(value['reference_manifest_sha256'] == REFERENCE_MANIFEST_SHA, 'R73 reference binding differs')
    return value, digest(data)


def margin_window(group):
    x0,y0,x1,y1 = group['union_bbox_xyxy']
    side = math.ceil(max(256., 1.2*(x1-x0), 1.2*(y1-y0)))
    width,height = min(1280,side),min(720,side)
    left = min(max(math.floor((x0+x1-width)/2),0),1280-width)
    top = min(max(math.floor((y0+y1-height)/2),0),720-height)
    window = [left,top,left+width,top+height]
    need(left<=x0 and top<=y0 and window[2]>=x1 and window[3]>=y1, 'Changed window excludes its group')
    return {**deepcopy(group), 'crop_xyxy':window, 'desired_square_side_px':side}


def load_prior(root):
    members = verified_zip(Path(root)/ARCHIVE_PATH, ARCHIVE_SHA, ARCHIVE_BYTES)
    names = ['summary','predictions','selected-indices','trigger-groups','crop-lineage','confirmation-decisions',
             'inference-calls','reference-labels','per-image','target-states']
    values = {name: read(members,name+('.json' if name=='summary' else '.json.gz')) for name in names}
    for path,expected in values['summary']['analysis_source_sha256'].items():
        need(digest((Path(root)/path).read_bytes())==expected, 'R72 source changed: '+path)
    return values


def reference_inputs(root, archived):
    base = Path(root)/REFERENCE_ROOT
    manifest = json.loads(prior.current.checked(base/'manifest.json',REFERENCE_MANIFEST_SHA))
    text = {'r67': archived['reference-labels']['r67'], 'r73': {}}
    hashes = {REFERENCE_ROOT+'/manifest.json': REFERENCE_MANIFEST_SHA}
    need(set(manifest['files'])==set(text['r67']), 'R73 image inventory differs')
    for image,spec in manifest['files'].items():
        path = base/spec['path']
        text['r73'][image] = prior.current.checked(path,spec['sha256'],spec['bytes']).decode()
        hashes[path.relative_to(root).as_posix()] = spec['sha256']
    refs = {ref:{image:parse_pose_labels(value,1280,720,ref+'/'+image) for image,value in images.items()} for ref,images in text.items()}
    expected = deepcopy(refs['r67'])
    expected['new_000090'][38]['bbox_xyxy'][2] = 615.
    need(refs['r73']==expected, 'R73 is not the fixed single-boundary amendment')
    return refs,text,hashes


def geometry(archived):
    groups,ledger = {},[]
    for role in prior.ROLES:
        groups[role] = {}
        for image,parts in archived['trigger-groups'][role].items():
            records = archived['predictions'][role]['baseline'][image]
            broad = prior.coverage_study.trigger_groups(records,'box_overlap')
            need(broad==parts['broad_groups'], 'R72 trigger groups fail replay')
            _,removals = prior.select(records,'corner_qualified_nms_060')
            requested = [g for g in broad if any(r['original_index'] in g['prediction_indices'] for r in removals)]
            need(requested==parts['requested_groups'], 'R72 requested groups fail replay')
            groups[role][image] = [margin_window(g) for g in requested]
            for before,after in zip(requested,groups[role][image]):
                ledger.append({'model':role,'image':image,'group_id':before['group_id'],
                    'union_bbox_xyxy':before['union_bbox_xyxy'],'before':before['crop_xyxy'],'after':after['crop_xyxy'],
                    'changed':before['crop_xyxy']!=after['crop_xyxy'],
                    'reuse_r72_crop_records':before['crop_xyxy']==after['crop_xyxy']})
    changed = [{k:r[k] for k in ['model','image','group_id','before','after']} for r in ledger if r['changed']]
    need(changed==CONTRACT['changed_windows'], 'Unexpected changed crop geometry')
    need(len(ledger)==9 and sum(r['changed'] for r in ledger)==3, 'Expected three changed and six reused groups')
    return groups,ledger


def prepare(root, inputs):
    protocol(root)
    archived = load_prior(root)
    reference_inputs(root,archived)
    geometry(archived)
    return prior.prepare(root,inputs)


def evaluate(references,outputs,selected,archived):
    matrices,scores,states,paired = [],{},{},[]
    for role,variants in outputs.items():
        scores[role],states[role] = {},{}
        for variant,predictions in variants.items():
            scores[role][variant],states[role][variant] = {},{}
            for reference,gold in references.items():
                measurement,per_image,cases = report(gold,predictions)
                row = {'model':role,'variant':variant,**matrix_row(reference,role+'/'+variant,measurement,cases,gold,predictions)}
                matrices.append(row)
                scores[role][variant][reference],states[role][variant][reference] = per_image,cases
                old_variant = {'baseline':'baseline','corner_qualified_suppression':'corner_qualified_suppression',
                    'r72_context_confirmation':'crop_confirmed_suppression'}.get(variant)
                if reference=='r67' and old_variant:
                    need(per_image==archived['per-image'][role][old_variant]['r67'], 'Saved R72 scoring changed')
        for variant in VARIANTS[1:]:
            for reference,gold in references.items():
                for before,after in zip(states[role]['baseline'][reference],states[role][variant][reference]):
                    image,gi = before['image'],before['reference_index']
                    need((image,gi)==(after['image'],after['reference_index']), 'Target order changed')
                    bi,ai = before['prediction_index'],after['prediction_index']
                    bp = outputs[role]['baseline'][image][bi] if bi is not None else None
                    ap = outputs[role][variant][image][ai] if ai is not None else None
                    original_ai = selected[role][variant][image][ai] if ai is not None else None
                    paired.append({'model':role,'variant':variant,'reference':reference,
                        'image':image,'reference_index':gi,'reference_id':f'{reference}/{image}/R{gi+1:03d}',
                        'detection_gain':not before['detected'] and after['detected'],
                        'detection_loss':before['detected'] and not after['detected'],
                        'baseline_identity_changed':bi!=original_ai,
                        'before':{**before,'baseline_prediction_index':bi,'known_corner_outcomes':prior.known_corner_outcomes(gold[image][gi],bp)},
                        'after':{**after,'baseline_prediction_index':original_ai,'known_corner_outcomes':prior.known_corner_outcomes(gold[image][gi],ap)}})
    return matrices,{'per-image':scores,'target-states':states,'paired-targets':paired}


def analyze(root,inputs,output,plan):
    import cv2
    import torch
    root,inputs,output = Path(root),Path(inputs),Path(output)
    _,protocol_sha = protocol(root)
    need(not output.exists() or not any(output.iterdir()), 'Choose a fresh R73 output directory')
    output.mkdir(parents=True,exist_ok=True)
    archived = load_prior(root)
    references,reference_text,reference_hashes = reference_inputs(root,archived)
    groups,ledger = geometry(archived)
    source_hashes = {'scripts/'+name:digest((root/'scripts'/name).read_bytes()) for name in SOURCES}
    baseline_hash = digest(encoded(archived['predictions']))
    old_crop_hash = digest(encoded(archived['crop-lineage']))
    needed_images = sorted({r['image'] for r in ledger if r['changed']})
    images,image_rows = {},{r['id']:r for r in plan['images']}
    for image in needed_images:
        path = inputs/'images'/(image+'.png')
        prior.current.checked(path,image_rows[image]['image_sha256'])
        images[image] = cv2.imread(str(path))
        need(images[image] is not None and images[image].shape==(720,1280,3),'Photograph dimensions differ')
    models,runtimes,states = {},{},{}
    for role in prior.ROLES:
        weights = inputs/plan['checkpoints'][role]['filename']
        prior.current.checked(weights,prior.MODEL_HASHES[role],prior.current.MODEL_BYTES)
        if not models:
            model,runtime,state = prior.crop.initialize_predictor(weights)
        else:
            model,runtime,state = prior.initialize_second(weights,type(models[prior.ROLES[0]].predictor))
        need(runtime['packages']==CONTRACT['runtime_packages'], 'Use the pinned CPU runtime packages')
        need(state==archived['summary']['runtime'][role]['frozen_fused_state_sha256'],'Fused model differs from R72')
        models[role],runtimes[role],states[role] = model,runtime,state
    # Match R72's measured effective setting even on a host with a different native default.
    torch.set_num_threads(8)
    need(torch.get_num_threads()==8 and torch.get_num_interop_threads()==1,'CPU thread setting differs')
    for runtime in runtimes.values():
        runtime.update(cpu_threads=8,cpu_interop_threads=1,
            thread_note='Eight effective intra-op threads match the recorded R72 execution. This is set after both native model setup calls.')
    calls,controls,rows = [],[],deepcopy(archived['crop-lineage'])

    def run_crop(role,image,group,kind):
        left,top,right,bottom = group['crop_xyxy']
        raster = np.ascontiguousarray(images[image][top:bottom,left:right])
        predictions,trace = prior.crop.predict(models[role],raster,768,f'{role}/{kind}/{image}/{group["group_id"]}')
        mapped = [prior.map_local_prediction(p,trace['unclipped_keypoints'][i],group,i)[1] for i,p in enumerate(predictions)]
        calls.append({'model':role,'image':image,'group_id':group['group_id'],'crop_xyxy':group['crop_xyxy'],'purpose':kind,**trace})
        return mapped,trace

    # Both exact old-window gates finish before the first changed-window inference.
    for role in prior.ROLES:
        item = next(r for r in ledger if r['model']==role and r['changed'])
        image,gid = item['image'],item['group_id']
        group = next(g for g in archived['trigger-groups'][role][image]['requested_groups'] if g['group_id']==gid)
        fresh,trace = run_crop(role,image,group,'old_window_control')
        old = archived['crop-lineage'][role][image][gid]
        old_trace = next(c for c in archived['inference-calls'] if c.get('group_id')==gid and c['model']==role and c['image']==image)
        need(fresh==old, 'R72 old-window prediction or mapping differs')
        keys = ['input_tensor_shape','input_tensor_sha256','unclipped_keypoints','transform','view_bgr_pixel_sha256']
        need(all(trace[k]==old_trace[k] for k in keys),'R72 old-window tensor or unclipped trace differs')
        controls.append({'model':role,'image':image,'group_id':gid,'rows_exact':True,'trace_exact':True,
            'crop_rows_sha256':digest(encoded(fresh)),'new_window_inference_started':False})
    for item in ledger:
        if not item['changed']:
            continue
        role,image,gid = item['model'],item['image'],item['group_id']
        group = next(g for g in groups[role][image] if g['group_id']==gid)
        rows[role][image][gid],_ = run_crop(role,image,group,'changed_window')
    need(len(calls)==5 and sum(c['purpose']=='changed_window' for c in calls)==3,'Unexpected inference-call count')
    selected,outputs,decisions = {},{},{}
    for role in prior.ROLES:
        selected[role],outputs[role],decisions[role] = {},{},{}
        for variant,old_variant in [('baseline','baseline'),('corner_qualified_suppression','corner_qualified_suppression'),('r72_context_confirmation','crop_confirmed_suppression')]:
            outputs[role][variant] = deepcopy(archived['predictions'][role][old_variant])
            selected[role][variant] = deepcopy(archived['selected-indices'][role][old_variant])
        selected[role][VARIANTS[-1]],outputs[role][VARIANTS[-1]] = {},{}
        for image,baseline in outputs[role]['baseline'].items():
            _,removals = prior.select(baseline,'corner_qualified_nms_060')
            decisions[role][image] = []
            for removal in removals:
                group = next(g for g in groups[role][image] if removal['original_index'] in g['prediction_indices'])
                gid = group['group_id']
                decision = prior.confirmation(baseline,removal,rows[role][image][gid])
                decisions[role][image].append({'group_id':gid,'crop_xyxy':group['crop_xyxy'],**decision})
            deleted = {d['original_index'] for d in decisions[role][image] if d['confirmed']}
            keep = [i for i in range(len(baseline)) if i not in deleted]
            need(set(selected[role]['corner_qualified_suppression'][image])<=set(keep),'New arm deleted an unproposed output')
            selected[role][VARIANTS[-1]][image] = keep
            outputs[role][VARIANTS[-1]][image] = [deepcopy(baseline[i]) for i in keep]
    matrix,evaluated = evaluate(references,outputs,selected,archived)
    for role in prior.ROLES:
        need(prior.current.state_hash(models[role].model)==states[role],'Frozen model state changed')
        prior.current.checked(inputs/plan['checkpoints'][role]['filename'],prior.MODEL_HASHES[role],prior.current.MODEL_BYTES)
        runtimes[role].update(frozen_fused_state_sha256=states[role],frozen_fused_state_unchanged=True,
            checkpoint_file_unchanged=True,cpu_threads_after_inference=torch.get_num_threads(),
            cpu_interop_threads_after_inference=torch.get_num_interop_threads())
    need(digest(encoded(archived['predictions']))==baseline_hash and digest(encoded(archived['crop-lineage']))==old_crop_hash,'Archived input records changed')
    for path,sha in {**source_hashes,**reference_hashes}.items():
        need(digest((root/path).read_bytes())==sha,'Input changed during inference: '+path)
    summary = {'schema':'cassette-crop-margin-r73-v1','status':'completed','contract':CONTRACT,
        'protocol_sha256':protocol_sha,'r72_archive_sha256':ARCHIVE_SHA,'analysis_source_sha256':source_hashes,
        'reference_input_sha256':reference_hashes,'checkpoints':plan['checkpoints'],'runtime':runtimes,
        'image_inputs':[{'id':image,'image_sha256':image_rows[image]['image_sha256']} for image in needed_images],
        'r72_baseline_records_sha256':baseline_hash,'r72_crop_records_sha256':old_crop_hash,
        'old_window_controls_exact':True,'unchanged_groups_reused':6,'changed_window_calls':3,
        'old_window_control_calls':2,'crop_calls':5,'setup_zero_image_warmups':2,
        'matrix':matrix,'crop_confirmations':{role:sum(d['confirmed'] for values in decisions[role].values() for d in values) for role in prior.ROLES},
        'fresh_crop_inference':True,'fresh_full_image_baseline_inference':False,'training':False,
        'optimizer_updates':0,'labels_changed_by_experiment':False,'threshold_search':False,
        'automatic_promotion':False,'development_only':True}
    records = {'geometry-ledger':ledger,'trigger-groups':groups,'crop-lineage':rows,
        'confirmation-decisions':decisions,'predictions':outputs,'selected-indices':selected,
        'runtime-controls':controls,'inference-calls':calls,'reference-labels':reference_text,**evaluated}
    return summary,records


def write_outputs(root,output,summary,records):
    payload = {'summary.json':encoded(summary),'protocol.json':(Path(root)/PROTOCOL_PATH).read_bytes()}
    payload.update({name+'.json.gz':gzip.compress(encoded(value),mtime=0) for name,value in records.items()})
    table = io.StringIO(newline='')
    rows = [{k:v for k,v in r.items() if k!='known_corner_groups'} for r in summary['matrix']]
    writer = csv.DictWriter(table,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    payload['matrix.csv'] = table.getvalue().encode()
    payload['inventory.json'] = encoded({name:{'bytes':len(data),'sha256':digest(data)} for name,data in payload.items()})
    for name,data in payload.items():
        prior.current.frozen(Path(output)/name,data)


def package_results(output,source_commit):
    need(re.fullmatch('[0-9a-f]{40}',source_commit) is not None,'Complete published source commit required')
    output = Path(output)
    inventory = json.loads((output/'inventory.json').read_bytes())
    payload = {name:(output/name).read_bytes() for name in inventory}
    need(all(spec=={'bytes':len(payload[name]),'sha256':digest(payload[name])} for name,spec in inventory.items()),'Saved result member differs')
    payload['source.json'] = encoded({'source_commit':source_commit,
        'analysis_source_sha256':json.loads(payload['summary.json'])['analysis_source_sha256']})
    payload['inventory.json'] = encoded({name:{'bytes':len(data),'sha256':digest(data)} for name,data in payload.items()})
    result = output/RESULT_NAME
    prior.current.fixed_zip(result,payload)
    need(verified_zip(result)==payload,'Result archive differs')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    plan = prepare(root,args.inputs)
    summary,records = analyze(root,args.inputs,args.output,plan)
    write_outputs(root,args.output,summary,records)
    print(json.dumps({'crop_confirmations':summary['crop_confirmations'],'matrix':summary['matrix']},indent=2))


if __name__=='__main__':
    main()

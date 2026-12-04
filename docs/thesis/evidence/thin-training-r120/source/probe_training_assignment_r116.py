#!/usr/bin/env python3
"""R116 prescribed current-state TRAIN assignment diagnostic; no optimizer.

prepare: verify all corrected TRAIN inputs, run one native augmentation pass,
and freeze two prediction-independent batches. Does not load a detector.
run: four native TRAIN forwards; two native loss contrasts per forward.
"""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import random
import resource
import shutil
import sys
import time
from types import SimpleNamespace
import numpy as np

sys.dont_write_bytecode = True
ROLES = ('candidate', 'reference')
CONDITIONS = ('native_pose', 'single_corner_ciou')
MODEL_SHA = {'candidate': '8f80e4ed6746f1dd2e7d23b524954f04c548c98cd8a999e6015861ab3b23222f',
             'reference': '43bbe3e276a91aa55e0ad7ceb88b268df324fa05971e605006b3519c5a77d8ff'}
KINDS = ('mixed', 'nonempty')
SELECTION = ('First batch of four in one seed46 native shuffled TRAIN loader pass containing an empty image and '
             'at least one target in each post-augmentation known-corner group0/1/2; plus the first batch of four '
             'with four nonempty images and all three groups. No predictions are available or used. '
             'If either is absent, stop without substitution. Retain every target in the two selected batches.')
TENSOR_KEYS = ('img', 'batch_idx', 'cls', 'bboxes', 'keypoints')


def need(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value, exclusive=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb' if exclusive else 'wb') as stream:
        stream.write(encode(value))


def arrdesc(value):
    value = np.ascontiguousarray(value)
    return {'dtype': str(value.dtype), 'shape': list(value.shape),
            'sha256': hashlib.sha256(value.tobytes()).hexdigest()}


def source_inventory(args):
    import ultralytics
    native = Path(ultralytics.__file__).resolve().parent
    paths = {'staging': args.evidence / 'staging.json', 'qfl_wrapper': args.repo / 'scripts/quality_focal_r61.py',
             'state_helper': args.repo / 'scripts/probe_classifier_balance_r108.py',
             'r113_driver': args.repo / 'scripts/run_training_labels_r113.py'}
    paths.update({'native/' + str(p.relative_to(native)): p for p in sorted(native.rglob('*.py'))})
    paths['native/cfg/default.yaml'] = native / 'cfg/default.yaml'
    for role in ROLES:
        p = args.models / (role + '-last.pt')
        need(sha(p) == MODEL_SHA[role], 'Checkpoint differs: ' + role)
        paths['checkpoint/' + role] = p
    return {name: {'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha(p)} for name, p in paths.items()}


def runtime():
    import torch
    import quality_focal_r61 as focal
    need(str(torch.__version__) == '2.14.1+cpu' and metadata.version('ultralytics') == '8.4.182'
         and np.__version__ == '2.4.6', 'Pinned CPU runtime differs')
    focal.verify_native_sources()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return torch


def prepare(args):
    need(not (args.output / 'intent.json').exists(), 'Existing preparation preserved')
    started = time.monotonic()
    torch = runtime()
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset, build_dataloader
    from ultralytics.data.augment import RandomPerspective, RandomFlip
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.utils.torch_utils import init_seeds
    stage = read(args.evidence / 'staging.json')
    recipe = stage['recipe']['settings']
    need(recipe['batch'] == 4 and recipe['imgsz'] == 1280 and recipe['seed'] == 46
         and recipe['mosaic'] == recipe['close_mosaic'] == recipe['mixup'] == recipe['cutmix'] == 0
         and recipe['epochs'] == 200 and recipe['rect'], 'Frozen R113 recipe differs')
    sources = source_inventory(args)
    save(args.output / 'intent.json', {'schema': 'r116-train-input-intent-v1', 'selection': SELECTION,
         'recipe': recipe, 'augmentation_epoch_context': 'Final epoch199 (zero-index), mosaic0 and close_mosaic0 throughout R113; same fixed transform settings at every epoch. Newly seeded diagnostic pass, not historical epoch reconstruction.',
         'model_loads': 0, 'model_forwards': 0, 'assignment_calls': 0, 'sources': sources})
    dataset = args.output / 'dataset'
    rows = [r for r in stage['roles']['candidate'] if r['split'] == 'train']
    need(len(rows) == 142, 'Corrected TRAIN photo count differs')
    census, verified = Counter(), []
    for row in rows:
        image = (args.originals / row['image_source'] if row['source_kind'] == 'original'
                 else args.output / 'cache' / row['image_source'])
        label = args.evidence / 'datasets/candidate' / row['label']
        need(sha(image) == row['image_sha256'] and sha(label) == row['label_sha256'], 'TRAIN bytes differ: ' + row['id'])
        values = np.asarray([list(map(float, l.split())) for l in label.read_text().splitlines()], np.float32).reshape(-1, 11)
        known = (values[:, [7, 10]] > 0).sum(1)
        census.update(known.tolist())
        for source, relative in ((image, row['image']), (label, row['label'])):
            target = dataset / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                need(sha(target) == sha(source), 'Different staged file preserved')
            else:
                shutil.copyfile(source, target)
        verified.append({**row, 'actual_image_source': str(image), 'actual_label_source': str(label),
                         'source_known_counts': np.bincount(known, minlength=3).tolist()})
    need(census == {0: 136, 1: 465, 2: 3397}, 'Corrected TRAIN census differs')
    cfg = get_cfg(overrides={**recipe, 'task': 'pose', 'mode': 'train', 'workers': 0, 'plots': False, 'verbose': False})
    data = {'names': {0: 'cassette_front'}, 'nc': 1, 'kpt_shape': [2, 3], 'flip_idx': [1, 0]}
    init_seeds(46, deterministic=True)
    ds = build_yolo_dataset(cfg, str(dataset / 'images/train'), 4, data, mode='train', stride=32)
    need(len(ds) == 142 and ds.augment and ds.rect, 'Native dataset contract differs')
    need(all(Path(x).stem in {r['id'] for r in rows} for x in ds.im_files), 'Unexpected TRAIN image')
    shuffle = bool(np.all(ds.batch_shapes == ds.batch_shapes[0]))
    loader = build_dataloader(ds, batch=4, workers=0, shuffle=shuffle, rank=-1, drop_last=False, device=torch.device('cpu'))
    # This is the same post-loader-construction seed reset used in R113.
    init_seeds(46, deterministic=True)
    observations = []
    original_affine, original_keypoints = RandomPerspective.apply_instances, RandomPerspective.apply_keypoints
    original_candidates, original_flip = RandomPerspective.box_candidates, RandomFlip.apply_instances
    active = {}
    def observed_keypoints(self, keypoints, M, size):
        before = keypoints[..., 2].copy()
        result = original_keypoints(self, keypoints, M, size)
        after = result[..., 2].copy()
        need(not np.any((before == 0) & (after > 0)), 'Native augmentation invented a known corner')
        active.update(before=before, after=after)
        return result
    def observed_candidates(*a, **kw):
        result = original_candidates(*a, **kw)
        active['keep'] = result.copy()
        return result
    def observed_affine(self, labels, params=None):
        active.clear()
        identity = Path(labels['im_file']).stem
        result = original_affine(self, labels, params)
        before, after, keep = active['before'], active['after'], active['keep']
        need(np.array_equal(result['instances'].keypoints[..., 2], after[keep]), 'Affine retained-corner audit differs')
        observations.append({'image': identity, 'source_rows': len(before), 'retained_source_rows_zero_based': np.flatnonzero(keep).tolist(),
             'source_visibility': before.tolist(), 'affine_visibility_all_source_rows': after.tolist(),
             'affine_matrix': params['M'].tolist(), 'scale': float(params['scale']), 'output_size': list(params['size'])})
        return result
    def observed_flip(self, labels, params=None):
        before = labels['instances'].keypoints[..., 2].copy()
        result = original_flip(self, labels, params)
        after = result['instances'].keypoints[..., 2].copy()
        need(np.array_equal(np.sort(before, 1), np.sort(after, 1)), 'Flip changed known-corner availability')
        return result
    RandomPerspective.apply_keypoints = observed_keypoints
    RandomPerspective.box_candidates = staticmethod(observed_candidates)
    RandomPerspective.apply_instances = observed_affine
    RandomFlip.apply_instances = observed_flip
    selected, pass_rows = {}, []
    try:
        for number, batch in enumerate(loader):
            batch = DetectionTrainer.preprocess_batch(SimpleNamespace(device=torch.device('cpu'), args=cfg), batch)
            ids = [Path(p).stem for p in batch['im_file']]
            arrays = {k: batch[k].cpu().numpy().copy() for k in TENSOR_KEYS}
            known = (arrays['keypoints'][..., 2] > 0).sum(-1)
            counts = np.bincount(arrays['batch_idx'].astype(int), minlength=len(ids))
            groups = np.bincount(known, minlength=3)
            entry = {'batch_index': number, 'image_ids': ids, 'target_counts': counts.tolist(),
                     'known_corner_counts': groups.tolist(), 'arrays': {k: arrdesc(v) for k, v in arrays.items()}}
            pass_rows.append(entry)
            kind = 'mixed' if (counts == 0).any() else 'nonempty'
            if len(ids) == 4 and np.all(groups > 0) and kind not in selected:
                path = args.output / ('batch-' + kind + '.npz')
                np.savez_compressed(path, **arrays)
                selected[kind] = {**entry, 'file': str(path), 'file_sha256': sha(path)}
    finally:
        RandomPerspective.apply_keypoints = original_keypoints
        RandomPerspective.box_candidates = staticmethod(original_candidates)
        RandomPerspective.apply_instances = original_affine
        RandomFlip.apply_instances = original_flip
    need(set(selected) == set(KINDS) and len(pass_rows) == 36, 'Prescribed batch coverage absent; no substitution')
    need(Counter(i for r in pass_rows for i in r['image_ids']) == Counter(r['id'] for r in rows), 'Pass exposure differs')
    need(len(observations) == 142, 'Expected one native affine application per TRAIN photo')
    save(args.output / 'input-validation.json', {'schema': 'r116-corrected-training-inputs-v1', 'status': 'passed',
         'photos': 142, 'fronts': 3998, 'known_counts': dict(census), 'source_images_and_labels': verified,
         'shuffle': shuffle, 'rectangular_batch_shapes': ds.batch_shapes.tolist(),
         'native_loader_pass': pass_rows, 'selected': selected, 'augmentation_audit': observations,
         'dataset_transform_repr': str(ds.transforms), 'resolved_cfg': dict(vars(cfg)),
         'preparation_seconds': time.monotonic()-started, 'model_loads': 0, 'model_forwards': 0, 'assignment_calls': 0})
    protocol = {'schema': 'r116-corrected-train-assignment-protocol-v1', 'selection': SELECTION, 'selected': selected,
         'question': 'Does exactly-one-known-corner CIoU-only one2one assignment transfer to actual corrected TRAIN inputs with native augmentation and current TRAIN BatchNorm?',
         'roles': list(ROLES), 'conditions': list(CONDITIONS), 'candidate_primary': True,
         'augmentation_context': 'Prescribed new seed46 pass of all142 corrected TRAIN photos at final-epoch settings; mosaic0 and close_mosaic0 throughout, so no epoch-dependent transform switch. Select by label availability only. Not a replay of historical epoch199 pixels or optimizer state.',
         'model_mode': 'Unfused FP32 model.train() including ordinary TRAIN BatchNorm. Each selected batch starts from the identical original checkpoint state; restore all parameters, persistent/nonpersistent buffers, module modes, requires_grad flags, RNG and head caches after its forward and criterion calls. No accumulated BN adaptation.',
         'criterion': 'Native E2ELoss/PoseLoss26 with existing beta2 QFL wrapper on both heads. Native final schedule updates199, one2one0.9/one2many0.1. One2one is primary; one2many remains native and its full loss/assignment is required identical between conditions.',
         'intervention': 'Only one2one GT rows with exactly one post-augmentation visibility>0 corner use nonnegative CIoU instead of native mean(nonnegative CIoU,known-corner OKS). Recompute full competition, top7/conflicts/top1/quality normalization. Zero/two-known pair formulas and all one2many formulas remain native. No GT deletion, corner invention, threshold or architecture change.',
         'scope': 'Two selected batches × two R113 final EMA checkpoints; both use the same corrected3998-label dataset and identical saved tensors. This is a current-state small-batch mechanism screen, not trained improvement or a population estimate.',
         'outputs': 'Full preassignment native inputs, all-anchor q/foreground/owners, all-target eligibility/top7/final masks and sparse pair geometry/quality, per-GT changes across all0/1/2-known groups, QFL/box/pose/RLE scalar effects and one2many parity. Finite arrays and exact state restoration.',
         'budget': {'model_loads': 2, 'model_forwards': 4, 'images_per_role': 8, 'native_E2E_calls': 8,
                    'native_PoseLoss26_calls': 16,
                    'native_assignment_calls': 16, 'backwards': 0, 'autograd_calls': 0, 'optimizer_updates': 0,
                    'EMA_updates': 0, 'recognition_evaluations': 0, 'parameter_sweeps': 0},
         'resource_budget': {'anticipated_loop_seconds': 90, 'maximum_loop_seconds': 300,
                    'anticipated_peak_RSS_bytes': 3*1024**3, 'maximum_peak_RSS_bytes': 8*1024**3,
                    'minimum_available_memory_bytes': 4*1024**3, 'threads': 2, 'interop_threads': 1,
                    'estimates_are_unmeasured': True, 'stop_policy': 'Guard before/after each forward/loss; in-flight native kernels are not interrupted. No automatic retry, seed change, reduced resolution, extra batch or relaxed gate.'},
         'recipe': recipe, 'sources': sources,
         'limits': ['Training-data reuse and small prescribed batch selection prevent generalization claims.',
                    'Final stripped EMA in TRAIN mode is a diagnostic state, not the historical online model.',
                    'No gradient/optimizer direction or updated detection accuracy is measured.',
                    'One2many stays native; this does not test applying the alternative to both training branches.',
                    'Zero/two-known ownership may change indirectly through competition and all normalized magnitudes may change.'],
         'promotion': False}
    save(args.output / 'protocol.json', protocol)
    save(args.output / 'freeze.json', {'runner_sha256': sha(__file__), 'protocol_sha256': sha(args.output/'protocol.json'),
         'input_validation_sha256': sha(args.output/'input-validation.json'), 'intent_sha256': sha(args.output/'intent.json'),
         'prepared_before_any_detector_load_forward_or_assignment': True})
    print(json.dumps({'selected': {k: {n:v for n,v in r.items() if n!='arrays'} for k,r in selected.items()},
                      'preparation_seconds':time.monotonic()-started},indent=2))


def observed_assigner(native, alternative, torch):
    from ultralytics.utils.tal import PoseTaskAlignedAssigner, TaskAlignedAssigner
    settings = {k:getattr(native,k) for k in ('topk','topk2','num_classes','alpha','beta','stride','eps')}
    class Observed(PoseTaskAlignedAssigner):
        def __init__(self):
            super().__init__(native.sigmas, **settings)
            self.capture = {}
        def forward(self, *a, **kw):
            self.capture.update({'input_'+str(i):v.detach().cpu().numpy().copy() for i,v in enumerate(a)})
            self.capture.update({'input_'+k:v.detach().cpu().numpy().copy() for k,v in kw.items()})
            out = super().forward(*a,**kw)
            self.capture.update({k:v.detach().cpu().numpy().copy() for k,v in zip(('labels','assigned_boxes','q','fg','owner'),out)})
            return out
        def pair_overlaps(self, indices, gt_bboxes, pd_bboxes, pd_kpts, gt_kpts):
            q = super().pair_overlaps(indices,gt_bboxes,pd_bboxes,pd_kpts,gt_kpts)
            c = TaskAlignedAssigner.pair_overlaps(self,indices,gt_bboxes,pd_bboxes)
            b,g,a = indices
            known = (gt_kpts[b,g,:,2]>0).sum(-1)
            value = torch.where(known==1,c,q) if alternative else q
            self.capture.update({k:v.detach().cpu().numpy().copy() for k,v in
                {'pair_batch':b,'pair_gt':g,'pair_anchor':a,'pair_known':known,'pair_ciou':c,
                 'native_pair_quality':q,'pair_quality':value}.items()})
            return value
        def select_candidates_in_gts(self,*a,**kw):
            value=super().select_candidates_in_gts(*a,**kw)
            self.capture['eligible']=value.detach().cpu().numpy().copy()
            return value
        def select_topk_candidates(self,*a,**kw):
            value=super().select_topk_candidates(*a,**kw)
            self.capture['topk']=value.detach().cpu().numpy().copy().astype(bool)
            return value
        def select_highest_overlaps(self,*a,**kw):
            value=super().select_highest_overlaps(*a,**kw)
            self.capture['mask']=value[2].detach().cpu().numpy().copy().astype(bool)
            return value
    return Observed()


def criterion_once(model, pred, batch, alternative, torch, focal):
    criterion = model.init_criterion()
    need(type(criterion).__name__=='E2ELoss','Criterion type differs')
    criterion.updates=199
    criterion.o2m=criterion.decay(199)
    criterion.o2o=max(criterion.total-criterion.o2m,0)
    need(criterion.o2m==.1 and criterion.o2o==.9,'Final branch weights differ')
    capture={}
    class QFL(torch.nn.Module):
        def __init__(self, original):
            super().__init__();self.original=original
        def forward(self,z,q):
            return focal.quality_focal_terms(z,q,2,self.original(z,q))
    losses={}
    for name in ('one2many','one2one'):
        branch=getattr(criterion,name)
        need(type(branch).__name__=='PoseLoss26' and branch.class_weights is None,'Native loss differs')
        branch.assigner=observed_assigner(branch.assigner,alternative and name=='one2one',torch)
        branch.bce=QFL(branch.bce)
        original_loss=branch.loss
        def observed_loss(values, targets, original_loss=original_loss, name=name, branch=branch):
            result=original_loss(values,targets)
            need(bool(torch.isfinite(result[0]).all()),'Nonfinite native branch loss')
            need(name not in losses,'Repeated native branch loss')
            losses[name]=result[0].detach().cpu().tolist()
            capture[name]=branch.assigner.capture
            return result
        branch.loss=observed_loss
    total=criterion(pred,batch)[0]
    need(bool(torch.isfinite(total).all()) and set(losses)=={'one2many','one2one'},'Native E2E call differs')
    losses['weighted']=total.detach().cpu().tolist()
    return losses,capture


def describe_targets(captures, batch, selected):
    rows=[]
    idx=batch['batch_idx'].cpu().numpy().astype(int)
    known=(batch['keypoints'][...,2].cpu().numpy()>0).sum(-1)
    for bi,image in enumerate(selected['image_ids']):
        local=known[idx==bi]
        for gi,k in enumerate(local):
            row={'image':image,'retained_target_row_zero_based':gi,'known_corners':int(k)}
            for condition in CONDITIONS:
                v=captures[condition]['one2one']; fg=v['fg'][bi].astype(bool); owner=v['owner'][bi]
                anchors=np.flatnonzero(fg & (owner==gi))
                values=[]
                for a in anchors:
                    box=v['input_1'][bi,a].astype(float);gt=v['input_4'][bi,gi].astype(float)
                    inter=np.maximum(np.minimum(box[2:],gt[2:])-np.maximum(box[:2],gt[:2]),0).prod()
                    union=np.maximum(box[2:]-box[:2],0).prod()+np.maximum(gt[2:]-gt[:2],0).prod()-inter
                    values.append({'anchor':int(a),'q':float(v['q'][bi,a,0]),'p':float(v['input_0'][bi,a,0]),
                                   'box_iou':float(inter/union) if union>0 else 0.0})
                row[condition]={'positives':values,'positive_count':len(values),'quality_sum':sum(x['q'] for x in values)}
            row['anchor_changed']=[x['anchor'] for x in row[CONDITIONS[0]]['positives']] != [x['anchor'] for x in row[CONDITIONS[1]]['positives']]
            rows.append(row)
    return rows


def run(args):
    freeze=read(args.output/'freeze.json');protocol=read(args.output/'protocol.json')
    need(sha(__file__)==freeze['runner_sha256'] and sha(args.output/'protocol.json')==freeze['protocol_sha256']
         and sha(args.output/'input-validation.json')==freeze['input_validation_sha256'],'Frozen preparation changed')
    need(source_inventory(args)==protocol['sources'],'Source/checkpoint identity changed')
    need(not (args.output/'execution.json').exists(),'Existing execution preserved; no automatic retry')
    torch=runtime()
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import BaseModel
    import quality_focal_r61 as focal
    import probe_classifier_balance_r108 as states
    counters={'model_loads':0,'model_forwards_started':0,'model_forwards_completed':0,
              'native_E2E_calls':0,'native_PoseLoss26_calls':0,'native_assignment_calls':0,'backwards':0,'optimizer_updates':0}
    phase={'name':'startup'};results=[];started=time.monotonic();hooks=[]
    def record(status,**extra):save(args.output/'execution.json',{'status':status,'phase':phase,**counters,**extra},False)
    def guard():
        need(time.monotonic()-started<=protocol['resource_budget']['maximum_loop_seconds'],'Wallclock budget exceeded')
        need(states.available_memory()>=4*1024**3,'Available memory below frozen guard')
        need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=8*1024**3,'RSS budget exceeded')
    def before(module,inputs):
        if isinstance(module,BaseModel):
            need(phase['name']=='forward' and counters['model_forwards_started']<4,'Unexpected detector forward')
            counters['model_forwards_started']+=1;record('running')
    def after(module,inputs,out):
        if isinstance(module,BaseModel):counters['model_forwards_completed']+=1
    record('running')
    hooks=[torch.nn.modules.module.register_module_forward_pre_hook(before),torch.nn.modules.module.register_module_forward_hook(after)]
    global_rng=states.rng_snapshot(torch)
    try:
        for role in ROLES:
            guard();phase.update(name='load',role=role);counters['model_loads']+=1;record('running')
            model=YOLO(str(args.models/(role+'-last.pt'))).model.float().cpu()
            need(counters['model_forwards_started']==counters['model_forwards_completed'],'Unexpected model-load forward')
            model.args=get_cfg(overrides={**protocol['recipe'],'task':'pose','mode':'train','workers':0})
            need(type(model.model[-1]).__name__=='Pose26' and model.model[-1].nc==1
                 and model.model[-1].kpt_shape==[2,3] and model.model[-1].reg_max==1,'Model head differs')
            need(sum(isinstance(m,torch.nn.BatchNorm2d) for m in model.modules())>10,'Unfused model required')
            for kind in KINDS:
                guard();selected=protocol['selected'][kind];path=Path(selected['file'])
                need(sha(path)==selected['file_sha256'],'Saved selected batch differs')
                with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
                need({k:arrdesc(v) for k,v in arrays.items()}==selected['arrays'],'Selected tensors differ')
                batch={k:torch.from_numpy(v) for k,v in arrays.items()}
                state=states.snapshot(model,torch);before_hash=states.model_hash(model)
                head=model.model[-1];caches={k:copy.deepcopy(getattr(head,k)) for k in ('shape','anchors','strides') if hasattr(head,k)}
                try:
                    model.train();phase.update(name='forward',role=role,batch=kind);record('running')
                    with torch.no_grad():pred=model(batch['img'])
                    need(set(pred)=={'one2many','one2one'},'Native TRAIN outputs differ')
                    guard();phase['name']='criterion';captures={};losses={}
                    for condition in CONDITIONS:
                        with torch.no_grad():
                            loss,capture=criterion_once(model,pred,batch,condition=='single_corner_ciou',torch,focal)
                        counters['native_E2E_calls']+=1;counters['native_PoseLoss26_calls']+=2;counters['native_assignment_calls']+=2
                        losses[condition]=loss;captures[condition]=capture
                        raw={branch+'/'+k:v for branch,values in capture.items() for k,v in values.items()}
                        raw.update({branch+'/raw_'+k:v.detach().cpu().numpy() for branch,values in pred.items()
                                    for k,v in values.items() if isinstance(v,torch.Tensor)})
                        need(all(np.isfinite(a).all() for a in raw.values()),'Nonfinite retained array')
                        np.savez_compressed(args.output/(role+'-'+kind+'-'+condition+'.npz'),**raw)
                        record('running');guard()
                    a,b=(captures[k] for k in CONDITIONS)
                    need(losses[CONDITIONS[0]]['one2many']==losses[CONDITIONS[1]]['one2many'],'Untreated one2many loss changed')
                    need(set(a['one2many'])==set(b['one2many']) and all(np.array_equal(v,b['one2many'][k]) for k,v in a['one2many'].items()),'Untreated one2many assignment changed')
                    for name in ('one2one',):
                        aa,bb=a[name],b[name]
                        for key in ('pair_batch','pair_gt','pair_anchor','pair_known','eligible'):
                            need(np.array_equal(aa[key],bb[key]),'Condition pair inventory differs')
                        other=aa['pair_known']!=1
                        need(np.array_equal(aa['pair_quality'][other],bb['pair_quality'][other]),'Zero/two-known pair formula changed')
                        need(np.array_equal(bb['pair_quality'][~other],bb['pair_ciou'][~other]),'One-known formula differs')
                    need(all(torch.equal(p,state['state'][n]) for n,p in model.named_parameters()),'Frozen parameter changed')
                    need(all(p.grad is None for p in model.parameters()),'Unexpected parameter gradient')
                    result={'role':role,'batch':kind,'image_ids':selected['image_ids'],'known_corner_counts':selected['known_corner_counts'],
                            'losses':losses,'one2many_exact_parity':True,'zero_two_pair_exact_parity':True,
                            'targets':describe_targets(captures,batch,selected),
                            'one2one_target_sum':{c:float(v['one2one']['q'].sum()) for c,v in captures.items()},
                            'changed_bn_buffer_count':sum(not torch.equal(v,state['buffers'][n]) for n,v in model.named_buffers()),
                            'state_sha256_before':before_hash}
                finally:
                    states.restore(model,state,torch)
                    for k,v in caches.items():setattr(head,k,v)
                need(states.model_hash(model)==before_hash,'Complete restored state differs')
                result.update(state_sha256_after=states.model_hash(model),state_restored=True)
                save(args.output/(role+'-'+kind+'-summary.json'),result);results.append(result)
                del pred,captures,state,batch,arrays
                print('Completed',role,kind,'with exact state restoration',flush=True)
            del model
        need(counters['model_forwards_started']==counters['model_forwards_completed']==4
             and counters['native_E2E_calls']==8 and counters['native_PoseLoss26_calls']==16
             and counters['native_assignment_calls']==16,'Frozen execution budget differs')
        save(args.output/'results.json',{'schema':'r116-current-train-assignment-results-v1','results':results,'counters':counters,
             'elapsed_seconds':time.monotonic()-started,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
             'limits':protocol['limits'],'promotion':False})
        record('complete',elapsed_seconds=time.monotonic()-started)
    except BaseException as error:
        record('failed',error_type=type(error).__name__,error=str(error),completed_cases=len(results));raise
    finally:
        for hook in hooks:hook.remove()
        states.rng_restore(torch,global_rng)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('prepare','run'))
    for name in ('repo','evidence','models','originals','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    for name in ('repo','evidence','models','originals','output'):setattr(args,name,getattr(args,name).resolve())
    sys.path.insert(0,str(args.repo/'scripts'))
    (prepare if args.command=='prepare' else run)(args)

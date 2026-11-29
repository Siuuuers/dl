#!/usr/bin/env python3
"""Matched native-decay versus constant-one2many training on the PR158 labels."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.request
from zipfile import ZipFile

sys.dont_write_bytecode = True
import run_training_label_comparison_r61 as prior
from branch_schedule_r76 import ARMS, FINAL_MANY, make_criterion, observe, expected
from evaluate_pose import INFERENCE, _prediction_records, parse_pose_labels
from pose_checkpoint import get_recipe, recipe_identity, check_loaded_pose_model, check_training_settings
from run_corner_average_r58 import clipped_prediction_indices

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'baomai-branch-schedule-r76'
RECIPE_ID, INITIAL_SHA = prior.RECIPE_ID, prior.INITIAL_SHA
ARCHIVE_SHA = '33dbf73b0d8e145fb0aa74184b16a306d148f0b177787349b13465e7b77c3974'
PLAN_SHA = '2eb13bd2cb4b7741ea6825da58158f1f43bd0ca6660098b2de1707434146d642'
ROWS_SHA = 'c280d9dd1ead78d60ba5fd7aefd0ccb7c18eed924e2f032f420db94c7de40d4f'
ARCHIVE_URL = 'https://raw.githubusercontent.com/Siuuuers/dl/6bde3b7a759604d605965d468e6102bf99bf7946/results/l4/baomai-training-label-comparison-r61-l4-001/baomai-training-label-comparison-r61-results.zip'
R73 = 'data/reviews/fronts-2026-11-29-r73'
R73_SHA = '34eac516fb6a989f143eca55db7bce9521d64cffe83d5d5da045f801dadede4c'
PROTOCOL_PATH = 'docs/thesis/evidence/branch-schedule-r76/protocol.json'
need, sha, read, encoded, frozen, save, checked, digest = prior.need, prior.sha, prior.read, prior.encoded, prior.frozen, prior.save, prior.checked, prior.digest


def protocol():
    return {'schema':'branch-schedule-r76-protocol-v1',
      'hypothesis':'The deployed one2many branch may benefit from retaining its initial optimization weight instead of decaying it.',
      'arms':{arm:{'initial_one2many':.8,'final_one2many':FINAL_MANY[arm],'one2one':'1-one2many','epochs':[expected(arm,e) for e in range(1,31)]} for arm in ARMS},
      'only_treatment':'Native E2ELoss.final_o2m:0.1 versus0.8; native constructor, update, assignments and loss bodies unchanged.',
      'training_scope':'exact PR158 reviewed training labels:137 photographs,3784 fronts,13 empty photographs',
      'initializer_sha256':INITIAL_SHA,'PR158_archive_sha256':ARCHIVE_SHA,'PR158_plan_sha256':PLAN_SHA,'reviewed_rows_sha256':ROWS_SHA,
      'recipe':recipe_identity(RECIPE_ID),'recipe_settings':get_recipe(RECIPE_ID),'budget_per_arm':prior.training_budget(137),
      'trainer_validation':'identical supplied664 labels, unchanged from PR158; final-epoch selection only',
      'evaluation':{**prior.PROTOCOL,'primary_reference':'r73','sensitivity_references':['supplied664','frozen666','r50']},
      'inference':'same ordinary one2many path, nativeNMS and postclip suppression, original and two-view corner averaging',
      'score_or_threshold_search':False,'automatic_promotion':False,'development_only':True,
      'native_one2one_backbone_inputs_detached':True,
      'interpretation':'One paired seed tests branch-balance allocation, including backbone/one2many gradient scale and weaker one2one-head emphasis. Equal weight sums do not imply equal gradient norms. No recognition improvement is assumed.'}


def source_files(root):
    pending={Path(__file__).name,'branch_schedule_r76.py','check_branch_schedule_r76.py','build_branch_schedule_r76_notebook.py'};seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        path=root/'scripts'/name;need(path.is_file(),'Missing source:'+name);seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules=[n.name for n in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for module in modules:
                candidate=module.split('.')[0]+'.py'
                if (root/'scripts'/candidate).is_file():pending.add(candidate)
    return {'scripts/'+name:sha(root/'scripts'/name) for name in sorted(seen)}


def source_identity(root, commit, driver_sha):
    need(root==ROOT and re.fullmatch('[0-9a-f]{40}',commit or '') and re.fullmatch('[0-9a-f]{64}',driver_sha or ''),'Complete published source identities required')
    need(subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()==commit,'Wrong source commit')
    need(not subprocess.check_output(['git','status','--porcelain','--untracked-files=all'],cwd=root,text=True).strip(),'Changed source preserved; use fresh pinned checkout')
    checked(Path(__file__),driver_sha)
    need(read(root/PROTOCOL_PATH)==protocol(),'Published protocol differs')
    files=source_files(root)
    for path in [root/PROTOCOL_PATH,root/R73/'manifest.json',*sorted((root/R73/'labels').glob('*.txt'))]:files[str(path.relative_to(root))]=sha(path)
    return {'commit':commit,'driver_sha256':driver_sha,'files_sha256':files}


def archived_plan(cache):
    with ZipFile(checked(cache/'training-labels-pr158.zip',ARCHIVE_SHA)) as archive:
        data=archive.read('plan.json');need(digest(data)==PLAN_SHA,'PR158 plan differs')
        plan=json.loads(data)
    need(digest(encoded(plan['roles']['reviewed_labels']))==ROWS_SHA,'Reviewed image/label inventory differs')
    need(plan['recipe_settings']==get_recipe(RECIPE_ID) and plan['initial_model']['sha256']==INITIAL_SHA,'Shared recipe/initializer differs')
    return plan


def plan_from_inputs(root, cache):
    original=archived_plan(cache)
    checked(root/R73/'manifest.json',R73_SHA)
    return {'schema':'branch-schedule-r76-plan-v1','protocol':protocol(),
      'roles':{arm:original['roles']['reviewed_labels'] for arm in ARMS},
      'counts':{arm:original['counts']['reviewed_labels'] for arm in ARMS},
      'initial_model':original['initial_model'],'recipe':original['recipe'],'recipe_settings':original['recipe_settings'],
      'budget_per_arm':original['budget_per_arm'],'references':original['references'],
      'PR158_archive_sha256':ARCHIVE_SHA,'PR158_plan_sha256':PLAN_SHA,'r73_manifest_sha256':R73_SHA,
      'annotation_values_modified':False,'final_epoch_selection':True,'automatic_promotion':False,
      'interpretation':protocol()['interpretation']}


def obtain(url, path, expected):
    if not path.exists():
        with urllib.request.urlopen(url,timeout=180) as response:data=response.read()
        need(digest(data)==expected,'Downloaded bytes differ:'+path.name)
        frozen(path,data)
    return checked(path,expected)


def prepare(root, work, cache, source):
    obtain(ARCHIVE_URL,cache/'training-labels-pr158.zip',ARCHIVE_SHA)
    plan=plan_from_inputs(root,cache)
    frozen(work/'plan.json',encoded(plan));frozen(work/'source.json',encoded(source))
    frozen(work/'inputs/training-labels-pr158.zip',(cache/'training-labels-pr158.zip').read_bytes())
    assets={r['image_source']:r['image_sha256'] for r in plan['roles'][ARMS[0]]}
    assets[plan['initial_model']['path']]=INITIAL_SHA
    def stage_asset(pair):
        name,identity=pair
        obtain(f'https://media.githubusercontent.com/media/Siuuuers/dl/{prior.ASSET_COMMIT}/{name}',cache/name,identity)
    with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(stage_asset,assets.items()))
    with ZipFile(work/'inputs/training-labels-pr158.zip') as archive:
        for arm,rows in plan['roles'].items():
            directory=work/'datasets'/arm
            for row in rows:
                payload=archive.read('source/'+row['label_source'])
                need(digest(payload)==row['label_sha256'],'Archived reviewed label differs')
                frozen(directory/row['label'],payload)
                image=checked(cache/row['image_source'],row['image_sha256'])
                destination=directory/row['image'];destination.parent.mkdir(parents=True,exist_ok=True)
                if not destination.exists():shutil.copyfile(image,destination)
                checked(destination,row['image_sha256'])
            frozen(directory/'data.yaml',encoded({'path':str(directory),'train':'images/train','val':'images/val','names':['cassette_front'],'kpt_shape':[2,3],'flip_idx':[1,0]}))
    frozen(work/'initializer/cassette_lower_epoch173.pt',(cache/plan['initial_model']['path']).read_bytes())
    verify_stage(root,work)
    frozen(work/'preflight.json',encoded({'status':'passed','source':source,'plan_sha256':sha(work/'plan.json'),'counts':plan['counts'],'budget_per_arm':plan['budget_per_arm'],'training_executed':False,'fresh_inference_executed':False}))
    print('Verified the exact PR158 reviewed photographs/labels and shared supplied initializer.',flush=True)


def verify_stage(root, work):
    plan=read(work/'plan.json')
    need(plan==plan_from_inputs(root,work/'inputs'),'Frozen plan/labels/recipe differ')
    checked(work/'initializer/cassette_lower_epoch173.pt',INITIAL_SHA)
    for arm,rows in plan['roles'].items():
        directory=work/'datasets'/arm
        need(read(directory/'data.yaml')=={'path':str(directory),'train':'images/train','val':'images/val','names':['cassette_front'],'kpt_shape':[2,3],'flip_idx':[1,0]},'Dataset configuration differs')
        for row in rows:
            checked(directory/row['image'],row['image_sha256']);checked(directory/row['label'],row['label_sha256'])
        for key,folder,suffix in [('image','images','.png'),('label','labels','.txt')]:
            need({str(p.relative_to(directory)) for p in (directory/folder).rglob('*'+suffix)}=={r[key] for r in rows},'Unexpected staged dataset file')
    return plan


def references(root, work):
    plan=read(work/'plan.json');result={}
    with ZipFile(checked(work/'inputs/training-labels-pr158.zip',ARCHIVE_SHA)) as archive:
        for name,descriptor in plan['references'].items():
            result[name]={}
            for identity,row in descriptor['labels'].items():
                payload=archive.read('source/'+row['path']);need(digest(payload)==row['sha256'],'Sensitivity reference differs')
                result[name][identity]=parse_pose_labels(payload.decode(),1280,720,identity)
            need(sum(map(len,result[name].values()))==descriptor['objects'],'Reference count differs')
    reference=read(checked(root/R73/'manifest.json',R73_SHA));result['r73']={}
    for identity,row in reference['files'].items():
        label=checked(root/R73/row['path'],row['sha256'])
        result['r73'][identity]=parse_pose_labels(label.read_text(),1280,720,identity)
    need(sum(map(len,result['r73'].values()))==658,'R73 count differs')
    return result


def verify_arm(work, arm, plan, runtime=None, trial=False):
    out=work/('resource-trial' if trial else arm);receipt=read(out/'receipt.json')
    need(receipt['role']==arm and receipt['trial']==trial and receipt['plan_sha256']==sha(work/'plan.json') and receipt['source_sha256']==sha(work/'source.json'),'Training receipt identity differs')
    need(receipt['status']==('trial-complete' if trial else 'complete') and receipt['updated'],'Training incomplete')
    if runtime is not None:need(receipt['runtime']==runtime,'Paired runtimes differ')
    schedule=receipt['consumed_branch_schedule']
    need(len(schedule)==receipt['batches'] and all(row['schedule']==expected(arm,row['epoch']) for row in schedule),'Consumed schedule differs')
    if trial:
        need(receipt['batches']==receipt['steps']==4 and receipt['optimizer_batch_indices']==[0,1,2,3],'Resource trial budget differs')
    else:
        budget=plan['budget_per_arm']
        need(receipt['epochs']==list(range(1,31)) and all(receipt[k]==budget[k] for k in ('batches','images','steps','optimizer_batch_indices')),'Completed budget differs')
        for relative,identity in receipt['artifacts'].items():checked(out/relative,identity)
        if arm==ARMS[1]:
            control=verify_arm(work,ARMS[0],plan,runtime)
            for key in ('initial_state_sha256','epoch_sample_order_sha256','epoch_consumed_tensor_sha256'):
                need(receipt[key]==control[key],'Paired initialization or consumed augmented batches differ:'+key)
    return receipt


def score(refs, native):
    measurement,details=prior.score_native(refs,native,baseline=ARMS[0])
    measurement['protocol']=protocol()['evaluation']
    measurement['r73_diagnostics']={}
    for arm in ARMS:
        measurement['r73_diagnostics'][arm]={}
        for output in ('original','two_view'):
            cases=details['cases']['r73'][arm][output]
            predictions=details['predictions'][arm][output]
            groups={}
            for known in (0,1,2):
                chosen=[r for r in cases if sum(p[2]>0 for p in refs['r73'][r['image']][r['reference_index']]['keypoints'])==known]
                groups[str(known)]={'fronts':len(chosen),'matched':sum(r['detected'] for r in chosen)}
            measurement['r73_diagnostics'][arm][output]={'known_corner_groups':groups,
              'invalid_outputs':sum(len(clipped_prediction_indices(p)) for p in predictions.values()),
              'empty_image_outputs':sum(len(predictions[i]) for i,targets in refs['r73'].items() if not targets)}
    measurement['r73_detection_changes']={}
    for output in ('original','two_view'):
        old=details['cases']['r73'][ARMS[0]][output];new=details['cases']['r73'][ARMS[1]][output]
        changes={'gained':[],'lost':[]}
        for a,b in zip(old,new):
            need((a['image'],a['reference_index'])==(b['image'],b['reference_index']),'Paired reference identity differs')
            identity=a['image']+'/R'+str(a['reference_index']+1).zfill(3)
            if not a['detected'] and b['detected']:changes['gained'].append(identity)
            if a['detected'] and not b['detected']:changes['lost'].append(identity)
        measurement['r73_detection_changes'][output]=changes
    return measurement,details


def train(root, work, arm, trial=False):
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.data.utils import img2label_paths
    from ultralytics.models.yolo.pose import PoseTrainer
    from ultralytics.utils import SETTINGS
    from rebuild_additional_front_pilot_r45 import runtime as native_runtime
    plan, runtime = verify_stage(root, work), native_runtime()
    guard=read(work/'cpu-guard.json')
    need(guard['status']=='passed' and guard['optimizer_updates']==0
         and guard['initial_native_control_candidate_loss_and_gradients_bitwise_equal'] is True,
         'Completed CPU criterion guard required')
    for name,identity in guard['source_sha256'].items():checked(root/'scripts'/name,identity)
    need(arm in ARMS and (not trial or arm == 'constant_many'), 'Unknown training role')
    directory, out = work / 'datasets' / arm, work / ('resource-trial' if trial else arm)
    budget = plan['budget_per_arm']
    if (out / 'receipt.json').exists():
        verify_arm(work, arm, plan, runtime, trial)
        print('Reusing verified completed', out.name, flush=True)
        return
    if not trial:
        verify_arm(work, 'constant_many', plan, runtime, trial=True)
        if arm == 'constant_many':
            verify_arm(work, 'native_decay', plan, runtime)
    need(not out.exists(), 'Incomplete run preserved; choose a fresh work directory: ' + str(out))
    out.mkdir(parents=True)
    initializer = checked(work / 'initializer/cassette_lower_epoch173.pt', INITIAL_SHA)
    progress = {'role': arm, 'trial': trial, 'runtime': runtime, 'plan_sha256': sha(work / 'plan.json'),
        'source_sha256': sha(work / 'source.json'), 'status': 'starting', 'epochs': [],
        'batches': 0, 'images': 0, 'steps': 0, 'optimizer_batch_indices': [],
        'epoch_sample_order_sha256': [], 'epoch_consumed_tensor_sha256': [],
        'consumed_branch_schedule': [], 'updated': False}
    def record():
        save(out / 'progress.json', progress)
    class TrialDone(Exception):
        pass
    class Trainer(PoseTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            need(self.world_size in (0, 1) and not self.ddp, 'Use one explicit GPU')
            for event, callback in (('on_train_epoch_start', self.start), ('on_train_batch_end', self.batch_done),
                                    ('on_train_epoch_end', self.epoch_done), ('on_model_save', self.saved)):
                self.add_callback(event, callback)
        def _build_train_pipeline(self):
            super()._build_train_pipeline()
            need(self.batch_size == budget['batch'] and len(self.train_loader) == budget['batches_per_epoch'], 'Actual batch count differs')
            for split, loader in (('train', self.train_loader), ('val', self.test_loader)):
                entries = {row['image']: row for row in plan['roles'][arm] if row['split'] == split}
                seen, cached = set(), loader.dataset.labels
                objects = sum(len(item['cls']) for item in cached)
                known = sum(int((item['keypoints'][:, :, 2] == 2).sum()) for item in cached)
                observed = {'images': len(loader.dataset), 'objects': objects, 'known_corners': known,
                            'unavailable_corners': 2 * objects - known, 'empty_images': sum(not len(item['cls']) for item in cached)}
                need(observed == plan['counts'][arm][split], 'Actual loader counts differ: ' + split)
                need(len(cached) == len(loader.dataset.im_files), 'Loader cache membership differs')
                for image, label, loaded in zip(loader.dataset.im_files, img2label_paths(loader.dataset.im_files), cached):
                    key = Path(image).resolve().relative_to(directory).as_posix()
                    row = entries[key]
                    need(Path(label).resolve() == directory / row['label'], 'Loader label path differs')
                    checked(image, row['image_sha256'])
                    text = checked(label, row['label_sha256']).read_text()
                    expected = np.array([[float(token) for token in line.split()] for line in text.splitlines() if line.strip()], dtype=np.float32).reshape(-1, 11)
                    actual = np.concatenate((loaded['cls'], loaded['bboxes'], loaded['keypoints'].reshape(-1, 6)), axis=1)
                    need(loaded.get('normalized') is True and loaded.get('bbox_format') == 'xywh' and actual.shape == expected.shape
                         and bool(np.allclose(actual, expected, rtol=0, atol=1e-7)), 'Cached coordinates differ: ' + row['id'])
                    seen.add(key)
                need(seen == set(entries), 'Loader photograph membership differs')
            check_training_settings(dict(vars(self.args)), RECIPE_ID, model=initializer, data=directory / 'data.yaml', device='0', project=out)
            progress['settings'] = dict(vars(self.args))
            h = hashlib.sha256()
            for name, tensor in sorted(self.model.state_dict().items()):
                value = tensor.detach().cpu().contiguous()
                h.update(name.encode() + str(value.dtype).encode() + str(tuple(value.shape)).encode() + value.numpy().tobytes())
            progress['initial_state_sha256'] = h.hexdigest()
            record()
        def start(self, trainer):
            self.seen, self.sample_order, self.nb = Counter(), [], 0
            self.consumed_tensors = []
            if not hasattr(self, '_schedule_criterion'):
                need(self.model is not self.ema.ema, 'Install schedule only after separate EMA creation')
                self._schedule_criterion = make_criterion(self.model, arm)
                self.model.criterion = self._schedule_criterion
            need(self.model.criterion is self._schedule_criterion
                 and getattr(self.ema.ema, 'criterion', None) is not self._schedule_criterion,
                 'Training-only criterion routing differs')
            observe(self._schedule_criterion, arm, self.epoch + 1)
        def preprocess_batch(self, batch):
            value = super().preprocess_batch(batch)
            self.ids = [Path(path).stem for path in value['im_file']]
            need(len(self.ids) == value['img'].shape[0], 'Batch photograph count differs')
            h = hashlib.sha256()
            for key in ('img', 'batch_idx', 'cls', 'bboxes', 'keypoints'):
                tensor = value[key].detach().cpu().contiguous()
                h.update(key.encode() + str(tensor.dtype).encode() + str(tuple(tensor.shape)).encode() + tensor.numpy().tobytes())
            self.consumed_tensors.append(h.hexdigest())
            self.consumed_schedule = observe(self._schedule_criterion, arm, self.epoch + 1)
            return value
        def optimizer_step(self):
            need(bool(torch.isfinite(self.loss).all()), 'Nonfinite training loss')
            gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
            need(gradients and all(bool(torch.isfinite(g).all()) for g in gradients), 'Missing or nonfinite gradients')
            parameter = next((p for group in self.optimizer.param_groups if group['lr'] > 0 for p in group['params']
                              if p.grad is not None and bool(torch.count_nonzero(p.grad))), None)
            need(parameter is not None, 'No nonzero gradient at positive learning rate')
            before = parameter.detach().clone()
            super().optimizer_step()
            need(bool(torch.isfinite(parameter).all()), 'Nonfinite parameter after update')
            progress['updated'] |= bool(torch.any(before != parameter.detach()))
            progress['steps'] += 1
            progress['optimizer_batch_indices'].append(progress['batches'])
        def batch_done(self, trainer):
            need(bool(torch.isfinite(self.loss).all()), 'Nonfinite batch loss')
            self.seen.update(self.ids)
            self.sample_order.append(self.ids)
            progress['consumed_branch_schedule'].append({'epoch': self.epoch + 1,
                'batch': self.nb + 1, 'schedule': self.consumed_schedule})
            self.nb += 1
            progress['batches'] += 1
            progress['images'] += len(self.ids)
            record()
            if trial and progress['batches'] == 4:
                need(progress['updated'] and progress['steps'] == 4, 'Trial did not update parameters')
                raise TrialDone()
        def epoch_done(self, trainer):
            need(self.nb == budget['batches_per_epoch'] and self.seen == Counter(row['id'] for row in plan['roles'][arm] if row['split'] == 'train'),
                 'Per-epoch image exposure differs')
            progress['epoch_sample_order_sha256'].append(digest(encoded(self.sample_order)))
            need(len(self.consumed_tensors) == self.nb, 'Consumed batch tensor inventory differs')
            progress['epoch_consumed_tensor_sha256'].append(digest(encoded(self.consumed_tensors)))
        def saved(self, trainer):
            need(self.last.is_file() and self.epoch + 1 == len(progress['epochs']) + 1, 'Saved epoch sequence differs')
            progress['epochs'].append(self.epoch + 1)
            record()
    SETTINGS.update({name: False for name in ('sync', 'clearml', 'comet', 'dvc', 'mlflow', 'raytune', 'tensorboard', 'wandb')})
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = YOLO(str(initializer))
    check_loaded_pose_model(model)
    try:
        model.train(trainer=Trainer, **get_recipe(RECIPE_ID), data=str(directory / 'data.yaml'), device='0', workers=0,
                    plots=False, verbose=False, project=str(out), name='fit', exist_ok=False)
        need(not trial, 'Trial did not stop at its fixed budget')
        need(progress['epochs'] == list(range(1, budget['epochs'] + 1)) and progress['updated']
             and all(progress[key] == budget[key] for key in ('batches', 'images', 'steps', 'optimizer_batch_indices')),
             'Completed training budget differs')
        with (out / 'fit/results.csv').open() as stream:
            need([int(row['epoch']) for row in csv.DictReader(stream)] == list(range(1, 31)), 'Training CSV epochs differ')
        verify_stage(root, work)
        progress['artifacts'] = {name: sha(out / name) for name in ('fit/weights/last.pt', 'fit/results.csv')}
        progress['status'] = 'complete'
    except TrialDone:
        progress['status'] = 'trial-complete'
    except Exception as error:
        progress['status'], progress['error'] = 'failed', str(error)
        record()
        raise
    record()
    save(out / 'receipt.json', progress)
    verify_arm(work, arm, plan, runtime, trial)
    print(arm, progress['status'], flush=True)


def evaluate(root, work):
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from rebuild_additional_front_pilot_r45 import runtime as native_runtime
    plan,runtime=verify_stage(root,work),native_runtime()
    receipts={arm:verify_arm(work,arm,plan,runtime) for arm in ARMS}
    refs=references(root,work);native={}
    for arm in ARMS:
        native[arm]={'original':{},'reflected':{}}
        model=YOLO(str(work/arm/'fit/weights/last.pt'));check_loaded_pose_model(model)
        for row in plan['roles'][arm]:
            if row['split']!='val':continue
            raster=cv2.imread(str(work/'datasets'/arm/row['image']))
            need(raster is not None and raster.shape==(720,1280,3),'Evaluation image differs')
            for view,array in [('original',raster),('reflected',np.ascontiguousarray(raster[:,::-1]))]:
                output=model.predict(source=array,device='0',conf=.25,**INFERENCE)[0]
                need(not model.predictor.model.end2end and not model.predictor.model.fp16,'Expected ordinary one2many FP32 inference')
                native[arm][view][row['id']]=_prediction_records(output)
        del model;torch.cuda.empty_cache()
    measurement,details=score(refs,native)
    result={'schema':'branch-schedule-r76-result-v1','status':'completed','training':True,'fresh_inference':True,'automatic_promotion':False,'development_only':True,
      'plan_sha256':sha(work/'plan.json'),'source_sha256':sha(work/'source.json'),'runtime':runtime,
      'model_sha256':{a:receipts[a]['artifacts']['fit/weights/last.pt'] for a in ARMS},'measurement':measurement,'interpretation':plan['interpretation']}
    files={'summary.json':encoded(result),'plan.json':(work/'plan.json').read_bytes(),'source.json':(work/'source.json').read_bytes(),
      'preflight.json':(work/'preflight.json').read_bytes(),'cpu-guard.json':(work/'cpu-guard.json').read_bytes(),
      'inputs/training-labels-pr158.zip':(work/'inputs/training-labels-pr158.zip').read_bytes()}
    for name,value in details.items():files[name+'.json.gz']=gzip.compress(encoded(value),mtime=0)
    for name,identity in read(work/'source.json')['files_sha256'].items():files['source/'+name]=checked(root/name,identity).read_bytes()
    for arm in ('resource-trial',*ARMS):
        for name in ('receipt.json','progress.json')+(() if arm=='resource-trial' else ('fit/results.csv',)):
            files['training/'+arm+'/'+name]=(work/arm/name).read_bytes()
    frozen(work/'summary.json',encoded(result))
    prior.package_evidence(work,files,{a:work/a/'fit/weights/last.pt' for a in ARMS},prefix=PREFIX)
    return verify_result(root,work)


def verify_result(root, work):
    plan=verify_stage(root,work);manifest=prior.verify_package(work,prefix=PREFIX);refs=references(root,work)
    with ZipFile(work/manifest['evidence_file']) as archive:
        result=json.loads(archive.read('summary.json'))
        need(result==read(work/'summary.json'),'Packaged summary differs')
        measurement,details=score(refs,json.loads(gzip.decompress(archive.read('native-predictions.json.gz'))))
        need(measurement==result['measurement'],'Recognition replay differs')
        for name,value in details.items():need(json.loads(gzip.decompress(archive.read(name+'.json.gz')))==value,'Evidence replay differs:'+name)
        for arm in ARMS:
            receipt=verify_arm(work,arm,plan,result['runtime'])
            need(receipt['artifacts']['fit/weights/last.pt']==result['model_sha256'][arm]==manifest['models'][arm]['model_sha256'],'Checkpoint differs')
    frozen(work/'verification.json',encoded({'status':'passed','models':2,'references':4,'outputs_per_model':2,
      'all_saved_scores_replayed':True,'equal_initial_state_sample_order_augmented_inputs':True,'branch_schedule_treatment_verified':True,
      'archive_sha256':sha(work/(PREFIX+'-upload.zip'))}))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','trial','train','evaluate','verify'))
    parser.add_argument('--root',type=Path,default=ROOT);parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--cache-dir',type=Path,required=True);parser.add_argument('--source-commit',required=True)
    parser.add_argument('--script-sha256',required=True);parser.add_argument('--arm',choices=ARMS)
    args=parser.parse_args();root,work,cache=args.root.resolve(),args.work.resolve(),args.cache_dir.resolve()
    need(all(not a.is_relative_to(b) and not b.is_relative_to(a) for a,b in ((root,work),(root,cache),(work,cache))),'Keep source, work and cache separate')
    source=source_identity(root,args.source_commit,args.script_sha256)
    if args.action=='prepare':prepare(root,work,cache,source);return
    need(read(work/'source.json')==source,'Saved source identity differs')
    if args.action in ('trial','train'):
        need(args.action=='trial' or args.arm is not None,'Choose a training arm')
        train(root,work,ARMS[1] if args.action=='trial' else args.arm,args.action=='trial')
    elif args.action=='evaluate':
        verify_result(root,work) if (work/'return-manifest.json').exists() else evaluate(root,work)
    else:verify_result(root,work)


if __name__=='__main__':main()

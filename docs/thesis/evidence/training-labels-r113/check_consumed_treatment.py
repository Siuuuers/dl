"""Bounded software check of real amended-image augmentation and trace guards."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
from ultralytics.cfg import get_cfg
from ultralytics.data import build_yolo_dataset
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.torch_utils import init_seeds

ROOT = Path('/workspace/scratch/bcf185354db3/analysis-r113/execution-source')
WORK = Path('/workspace/scratch/bcf185354db3/analysis-r113/preflight/work')
ARCHIVE = Path('/workspace/scratch/bcf185354db3/analysis-r113/recovery/pr137/baomai-additional-front-pilot-r47-results.zip')
sys.path.insert(0, str(ROOT/'scripts'))
import run_training_labels_r113 as runner

torch.set_num_threads(2)
plan = runner.verify_stage(ROOT, WORK, ARCHIVE)
prefixes = runner.verify_prefix_pair(ROOT, WORK, plan, 'cpu-prefix')
settings = runner.recipe()
datasets = {}
for role in runner.ROLES:
    folder = WORK/'datasets'/role
    config = get_cfg(overrides={**settings,'task':'pose','mode':'train','workers':0})
    datasets[role] = build_yolo_dataset(config, str(folder/'images/train'), 4,
        runner.cohort.dataset_config(folder), mode='train', rect=False, stride=32)

records = []
for identity in runner.CHANGED_IMAGES:
    transformed = {}
    for role in runner.ROLES:
        dataset = datasets[role]
        indices = [i for i, name in enumerate(dataset.im_files) if Path(name).stem == identity]
        assert len(indices)==1
        init_seeds(46, deterministic=True)
        item = dataset[indices[0]]
        batch = YOLODataset.collate_fn([item])
        batch['img'] = batch['img'].float()/255
        transformed[role] = {'batch_index':0,'epoch':1,'image_ids':[identity],**runner.consumed_trace(batch)}
    pairing=runner.verify_trace_pair([transformed['reference']], [transformed['candidate']])
    assert pairing['amended_image_label_different_batches'].get(identity)==1, identity
    records.append({'image':identity,'seed':46,'trace':transformed,'pairing':pairing})

base=copy.deepcopy(records[0]['trace']['reference'])
base['image_ids'].append('unamended-control')
base['labels_by_image']['unamended-control']=copy.deepcopy(base['labels_by_image'][runner.CHANGED_IMAGES[0]])
candidate=copy.deepcopy(base)
candidate['labels_by_image'][runner.CHANGED_IMAGES[0]]['bboxes']['sha256']='intended-correction'
candidate['consumed_tensor_sha256']='intended-changed-label-hash'
runner.verify_trace_pair([base],[candidate])
rejected={}
for case in ('untreated-label','pixel','order','missing-batch'):
    bad=copy.deepcopy(candidate)
    if case=='untreated-label':bad['labels_by_image']['unamended-control']['keypoints']['sha256']='unplanned'
    elif case=='pixel':bad['image_tensor']['sha256']='changed-pixels'
    elif case=='order':bad['image_ids'].reverse()
    try:runner.verify_trace_pair([base],[] if case=='missing-batch' else [bad])
    except RuntimeError as exc:rejected[case]=str(exc)
    else:raise AssertionError(case+' was accepted')

result={'status':'passed','scope':'Disposable CPU software validation. No full training, recognition inference or accuracy comparison.',
    'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
    'source_tree':subprocess.check_output(['git','rev-parse','HEAD^{tree}'],cwd=ROOT,text=True).strip(),
    'driver_sha256':runner.sha(ROOT/'scripts/run_training_labels_r113.py'),
    'protocol_sha256':runner.sha(ROOT/runner.PROTOCOL_PATH),'overlay_sha256':runner.OVERLAY_SHA,
    'actual_staged_counts':plan['counts'],'cpu_prefix_receipts':prefixes,
    'training_batch_forwards':4,'training_backwards':4,'optimizer_updates':4,
    'training_image_presentations':8,'full_training_epochs':0,
    'model_construction_stride_probes_not_counted_as_training_batches':True,
    'augmentation_only_samples':4,'augmentation_seed':46,'augmentation_records':records,
    'pairing_negative_cases_rejected':rejected,'checker_sha256':runner.sha(__file__)}
runner.save(Path(__file__).with_name('validation.json'),result)
print(json.dumps({'status':'passed','actual_staged_counts':plan['counts'],'cpu_prefix_receipts':prefixes,
    'augmented_images':[r['image'] for r in records],'rejected':rejected,'training_updates':4},indent=2))

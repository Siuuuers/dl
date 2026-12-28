"""Exercise the actual pinned InfiniteDataLoader on an explicit synthetic tensor dataset."""
from pathlib import Path
from collections import Counter
import hashlib
import importlib.metadata
import itertools
import json
import random
import sys

ROOT=Path('/workspace/scratch/07941ed53701/dl')
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import torch
from torch.utils.data import Dataset
from ultralytics.data.build import InfiniteDataLoader
import ultralytics.data.build as native_build
from real_front_slots_r139 import (build_schedule, FixedSlotSampling, validate_state,
                                   slot_records, planned_ids, SlotError, digest, self_check)

base=[f'fixture_{i:03d}' for i in range(142)]
plan=build_schedule(base,base[:13],source_inventory_sha256=digest(base),
                    bank_manifest_sha256=digest({'synthetic_new_id':'frame_0127'}))
checks=[]
def demand(condition,name):
    if not condition:raise AssertionError(name)
    checks.append(name)

class TensorFixture(Dataset):
    def __init__(self):
        # Reverse staged ordering to make accidental index-based substitution detectable.
        self.ids=list(reversed(plan['union_image_ids']))
        self.im_files=['/synthetic-union/'+i+'.png' for i in self.ids]
        self.batch_shapes=np.repeat(np.array([[32,32]],dtype=np.int32),36,axis=0)
        self.getitem_ids=[]
    def __len__(self):return 143
    def __getitem__(self,index):
        self.getitem_ids.append(self.ids[index])
        return {'im_file':self.im_files[index],
                'img':torch.full((3,32,32),index,dtype=torch.uint8)}
    @staticmethod
    def collate_fn(rows):
        return {'im_file':[row['im_file'] for row in rows],
                'img':torch.stack([row['img'] for row in rows])}

def create(data):
    return InfiniteDataLoader(data,batch_size=4,shuffle=False,num_workers=0,
       collate_fn=data.collate_fn,pin_memory=False,drop_last=False,
       generator=torch.Generator().manual_seed(47))

states={};batch_rows={}
for role in ['reference','candidate']:
    data=TensorFixture();original=create(data);sampler=FixedSlotSampling(plan,role)
    py_before=random.getstate();np_before=np.random.get_state();torch_before=torch.get_rng_state().clone()
    wrapped=sampler.install(original)
    demand(not data.getitem_ids and not sampler.epochs,role+' installation requests no image or pass')
    demand(random.getstate()==py_before and all(np.array_equal(a,b) for a,b in zip(np.random.get_state(),np_before))
           and torch.equal(torch.get_rng_state(),torch_before),role+' wrapper preserves process-global RNG positions')
    demand(len(original)==len(wrapped)==36 and len(wrapped.sampler)==142,role+' union143 remaps to142 slots')
    records=[]
    for epoch in [1,2]:
        sampler.start_epoch(epoch)
        lengths=[]
        for j,batch in enumerate(wrapped):
            ids=[Path(p).stem for p in batch['im_file']]
            if epoch==1 and j==0:
                try:sampler.record_batch(list(reversed(ids)),epoch)
                except SlotError:checks.append(role+' wrong consumed order rejected')
                else:raise AssertionError('wrong order accepted')
            trace=sampler.record_batch(ids,epoch)
            demand(trace==slot_records(plan,role,epoch,j*4,len(ids)),f'{role} pass{epoch} batch{j} actual mapping')
            lengths.append(len(ids))
            records.append({'epoch':epoch,'batch':j,'image_ids':ids,'slot_trace':trace,
                            'tensor_shape':list(batch['img'].shape)})
        sampler.finish_epoch(epoch)
        demand(lengths==[4]*35+[2],f'{role} pass{epoch} final batch has2')
    state=sampler.state()
    result=validate_state(state,plan,role,complete_passes=2)
    demand(result['images']==284 and result['batches']==72,role+' two native passes complete')
    demand(data.getitem_ids==sum((planned_ids(plan,role,e) for e in [1,2]),[]),role+' actual getitem stream equals plan')
    demand(data.getitem_ids.count('frame_0127')==(2 if role=='candidate' else 0),role+' actual new-image dose')
    demand(all(data.getitem_ids.count(i)==2 for i in base[:13]),role+' actual empties preserved')
    altered=json.loads(json.dumps(state));altered['epochs'][-1]['observed_image_ids'].pop()
    try:validate_state(altered,plan,role,complete_passes=2)
    except SlotError:checks.append(role+' missing final image rejected')
    else:raise AssertionError('incomplete actual exposure accepted')
    wrapped.close();states[role]=state;batch_rows[role]=records

for a,b in zip(batch_rows['reference'],batch_rows['candidate']):
    demand([s['base_image_id'] for s in a['slot_trace']]==[s['base_image_id'] for s in b['slot_trace']],
           'paired base identity order at batch'+str((a['epoch']-1)*36+a['batch']))
needles={role:Counter(row['is_substitution'] for batch in records for row in batch['slot_trace'])
         for role,records in batch_rows.items()}
result={'schema':'r139-actual-native-loader-synthetic-fixture-v1','status':'pass',
    'scope':'Actual pinned InfiniteDataLoader and helper on synthetic32x32uint8 tensors; no cassette pixels, native augmentation, model or training criterion are exercised.',
    'runtime':{k:importlib.metadata.version(k) for k in ['torch','torchvision','ultralytics','numpy']},
    'native_build_sha256':hashlib.sha256(Path(native_build.__file__).read_bytes()).hexdigest(),
    'helper_sha256':hashlib.sha256((ROOT/'scripts/real_front_slots_r139.py').read_bytes()).hexdigest(),
    'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'check_count':len(checks),'checks':checks,'per_role_passes':2,'per_role_batches':72,
    'per_role_image_presentations':284,'substitution_counts':{r:dict(c) for r,c in needles.items()},
    'native_loader_executed':True,'synthetic_dataset':True,'cassette_pipeline_executed':False,
    'augmentation_executed':False,'model_forwards':0,'optimizer_updates':0,
    'self_check':self_check(),'states':states}
(OUT/'native-loader-fixture.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['checks','states','self_check']},indent=2))

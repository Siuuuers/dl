#!/usr/bin/env python3
"""Small CPU loss/gradient preflight; no optimizer step or recognition claim."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

from branch_schedule_r76 import ARMS, make_criterion, expected, observe
from check_partial_classification_r51 import run_criterion, assert_same, same_tensor
import run_branch_schedule_r76 as study


def run(root,work):
    plan=study.verify_stage(root,work)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(46)
    dataset=work/'datasets'/ARMS[0]
    candidates=[]
    for row in plan['roles'][ARMS[0]]:
        if row['split']!='train':continue
        values=[list(map(float,line.split())) for line in (dataset/row['label']).read_text().splitlines() if line.strip()]
        counts=[sum(v[i]>0 for i in (7,10)) for v in values]
        if 2 in counts and any(k<2 for k in counts):candidates.append((row,values))
    study.need(len(candidates)>=2,'Need two real mixed-visibility training images')
    chosen=candidates[:2];images=[];rows=[]
    for index,(entry,values) in enumerate(chosen):
        image=Image.open(dataset/entry['image']).convert('RGB').resize((320,192))
        images.append(torch.from_numpy(np.array(image)).permute(2,0,1).float()/255)
        rows.extend((index,v) for v in values)
    images.append(torch.zeros_like(images[0]))
    batch={'img':torch.stack(images),'batch_idx':torch.tensor([i for i,v in rows],dtype=torch.float32),
      'cls':torch.tensor([[v[0]] for i,v in rows]),'bboxes':torch.tensor([v[1:5] for i,v in rows]),
      'keypoints':torch.tensor([v[5:] for i,v in rows]).reshape(-1,2,3)}
    model=YOLO(str(work/'initializer/cassette_lower_epoch173.pt')).model.float().cpu().train()
    model.requires_grad_(True)
    model.args=get_cfg(overrides={**plan['recipe_settings'],'task':'pose','mode':'train'})
    initial=deepcopy(model.state_dict())
    with torch.no_grad():predictions=model(batch['img'])
    native=run_criterion(model,model.init_criterion(),predictions,batch)
    control=run_criterion(model,make_criterion(model,ARMS[0]),predictions,batch)
    candidate=run_criterion(model,make_criterion(model,ARMS[1]),predictions,batch)
    assert_same(native,control);assert_same(control,candidate)
    schedules={};criteria={}
    for arm in ARMS:
        criterion=make_criterion(model,arm);schedules[arm]=[]
        for epoch in range(1,31):
            schedules[arm].append(observe(criterion,arm,epoch))
            if epoch<30:criterion.update()
        criteria[arm]=criterion
    ends={arm:run_criterion(model,criteria[arm],predictions,batch) for arm in ARMS}
    ratios={'one2many':.8/.1,'one2one':(1-.8)/(1-.1)};max_errors={}
    for branch in ratios:
        for a,b in zip(ends[ARMS[0]]['assigned'][branch],ends[ARMS[1]]['assigned'][branch]):same_tensor(a,b)
        for key,a in ends[ARMS[0]]['gradients'][branch].items():
            b=ends[ARMS[1]]['gradients'][branch][key]
            torch.testing.assert_close(b,a*ratios[branch],rtol=2e-5,atol=2e-7)
            max_errors[branch+'/'+key]=float((b-a*ratios[branch]).abs().max())
    full=[]
    for arm in ARMS:
        model.load_state_dict(initial);model.zero_grad(set_to_none=True);torch.manual_seed(46)
        criterion=make_criterion(model,arm)
        for _ in range(29):criterion.update()
        predictions=model(batch['img']);loss,_=criterion(predictions,batch)
        study.need(bool(torch.isfinite(loss).all()),'Nonfinite full-network loss')
        loss.sum().backward()
        gradients={n:p.grad.detach() for n,p in model.named_parameters() if p.grad is not None}
        study.need(gradients and all(bool(torch.isfinite(g).all()) for g in gradients.values()),'Nonfinite full-network gradient')
        full.append({'arm':arm,'loss_components':loss.detach().tolist(),'parameter_tensors_with_gradient':len(gradients),
          'gradient_l2':float(sum(g.double().square().sum() for g in gradients.values()).sqrt())})
    model.load_state_dict(initial);model.zero_grad(set_to_none=True)
    study.need(all(torch.equal(v,model.state_dict()[k]) for k,v in initial.items()),'Guard failed to restore state')
    result={'schema':'branch-schedule-r76-cpu-guard-v1','status':'passed','optimizer_updates':0,
      'model_forwards':3,'guard_input_shape':list(batch['img'].shape),'guard_is_training_or_accuracy_run':False,
      'images':[{'image_id':r['id'],'image_sha256':r['image_sha256'],'label_sha256':r['label_sha256']} for r,v in chosen],
      'extra_image':'synthetic blank','initializer_sha256':study.INITIAL_SHA,
      'initial_native_control_candidate_loss_and_gradients_bitwise_equal':True,
      'native_schedules':schedules,'final_epoch_branch_gradient_ratios':ratios,
      'final_epoch_gradient_scaling_max_abs_errors':max_errors,'assignments_unchanged_at_fixed_predictions':True,
      'finite_full_network_final_epoch_gradients':full,'model_state_restored':True,
      'source_sha256':{name:study.sha(root/'scripts'/name) for name in ('branch_schedule_r76.py','check_branch_schedule_r76.py','run_branch_schedule_r76.py')},
      'limits':['320x192 resized CPU guard is not the fixed1280-pixel training geometry.',
        'Finite gradients and expected weighting establish implementation behavior, not recognition improvement.']}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=study.ROOT)
    parser.add_argument('--work',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=run(args.root.resolve(),args.work.resolve())
    study.frozen(args.output,study.encoded(result));print(json.dumps(result,indent=2))


if __name__=='__main__':main()

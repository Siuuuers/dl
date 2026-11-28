#!/usr/bin/env python3
"""Independent arithmetic for the saved R74 assignment/box-gradient diagnostic.

This verifier imports no project or Ultralytics implementation. Formula scope:
Ultralytics 8.4.182 utils/tal.py (geometry, assignment, quality normalization),
utils/metrics.py (CIoU with detached alpha) and utils/loss.py (box objective).
Their exact source hashes are bound separately in the completed receipt.
No image/model forward pass or model-parameter backward call is performed here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import zipfile

import numpy as np
import torch


NATIVE_FORMULAS = {
    'utils/tal.py': {'sha256': '7fc3127e4b094247ccbbcf8af9829972295f96fc53027313ef51b076d27274cd',
        'functions': ['TaskAlignedAssigner.select_candidates_in_gts',
                      'TaskAlignedAssigner.select_topk_candidates',
                      'TaskAlignedAssigner.select_highest_overlaps',
                      'TaskAlignedAssigner._forward', 'PoseTaskAlignedAssigner.pair_overlaps'],
        'role': 'Candidate geometry, native top-k/conflict rules, known-only OKS mixture and per-target normalized q'},
    'utils/metrics.py': {'sha256': 'e2f216964bb0d89ac26efecb4e0a76750b554d2e670a27e6ed4a8f42d998b2a0',
        'functions': ['bbox_iou'], 'role': 'CIoU forward value and native detached-alpha box derivative'},
    'utils/loss.py': {'sha256': 'f8db64a3093ef310b23cb83d587dd5c8aa3db20a27da94d95a62a734a6c055d2',
        'functions': ['BboxLoss.forward', 'PoseLoss26.loss', 'E2ELoss'],
        'role': 'Detached q/Z weighting, CIoU and normalized L1, and scope before the scheduled branch multiplier'},
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith('.gz') else data)


def rows(value):
    return value['rows'] if isinstance(value, dict) else value


class Checks:
    def __init__(self):
        self.counts = Counter()
        self.errors = defaultdict(float)

    def exact(self, actual, expected, label):
        a, b = np.asarray(actual), np.asarray(expected)
        assert a.shape == b.shape and np.array_equal(a, b), (label, a.shape, b.shape)
        self.counts[label] += 1

    def close(self, actual, expected, label, atol=2e-6, rtol=2e-5):
        a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), label
        error = float(np.max(np.abs(a-b))) if a.size else 0.
        assert np.allclose(a, b, atol=atol, rtol=rtol), (label, error, atol, rtol)
        self.counts[label] += 1
        self.errors[label] = max(self.errors[label], error)


def center_lattice(input_hw=(736, 1280), strides=(8, 16, 32)):
    points, all_strides = [], []
    for stride in strides:
        h, w = [int(x)//stride for x in input_hw]
        y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                              torch.arange(w, dtype=torch.float32), indexing='ij')
        centers = torch.stack((x+.5, y+.5), -1).reshape(-1, 2)*stride
        points.append(centers)
        all_strides.append(torch.full((len(centers),), float(stride)))
    return torch.cat(points), torch.cat(all_strides)


def eligible_centers(boxes, centers, floor_side=16., eps=1e-9):
    # Native geometry first converts xyxy -> xywh, floors tiny sides, then returns xyxy.
    centers_gt = (boxes[:, :2]+boxes[:, 2:])/2
    sizes = boxes[:, 2:]-boxes[:, :2]
    sizes = torch.where(sizes < floor_side, torch.tensor(floor_side, dtype=boxes.dtype), sizes)
    lo, hi = centers_gt-sizes/2, centers_gt+sizes/2
    return ((centers[None, :, 0]-lo[:, None, 0] > eps)
            & (centers[None, :, 1]-lo[:, None, 1] > eps)
            & (hi[:, None, 0]-centers[None, :, 0] > eps)
            & (hi[:, None, 1]-centers[None, :, 1] > eps))


def ciou(first, second, eps=1e-7):
    # Complete IoU in the pinned source adds epsilon to heights and union.
    ax1, ay1, ax2, ay2 = first.unbind(-1)
    bx1, by1, bx2, by2 = second.unbind(-1)
    aw, ah = ax2-ax1, ay2-ay1+eps
    bw, bh = bx2-bx1, by2-by1+eps
    intersection = (torch.minimum(ax2,bx2)-torch.maximum(ax1,bx1)).clamp(min=0) * (torch.minimum(ay2,by2)-torch.maximum(ay1,by1)).clamp(min=0)
    overlap = intersection/(aw*ah+bw*bh-intersection+eps)
    cw, ch = torch.maximum(ax2,bx2)-torch.minimum(ax1,bx1), torch.maximum(ay2,by2)-torch.minimum(ay1,by1)
    center_distance = ((bx1+bx2-ax1-ax2).square()+(by1+by2-ay1-ay2).square())/4
    aspect = (4/math.pi**2)*(torch.atan(bw/bh)-torch.atan(aw/ah)).square()
    alpha = (aspect/(1-overlap+aspect+eps)).detach()
    return overlap-(center_distance/(cw.square()+ch.square()+eps)+aspect*alpha)


def quality_components(gt_boxes, pred_boxes, gt_points, pred_points, sigmas, eps):
    box_quality = ciou(gt_boxes,pred_boxes).clamp(min=0)
    visible = gt_points[..., 2] > 0
    area = (gt_boxes[:,2:]-gt_boxes[:,:2]).prod(-1,keepdim=True)*.53
    distance = (pred_points.float()-gt_points[...,:2]).square().sum(-1)
    oks = ((-distance/((2*sigmas).square()*(area+eps)*2)).exp()*visible).sum(-1)/visible.sum(-1).clamp(min=1)
    quality = torch.where(visible.any(-1),(box_quality+oks.to(box_quality.dtype))/2,box_quality)
    return box_quality, oks, quality


def reconstruct_assignment(primitive, parameters, sigmas, input_hw):
    centers, strides = center_lattice(input_hw, parameters['stride'])
    ids = torch.tensor(primitive['anchor_indices'].astype(np.int64))
    boxes = torch.tensor(primitive['gt_boxes'])
    points = torch.tensor(primitive['gt_points'])
    n, g = len(centers), len(boxes)
    p = torch.tensor(primitive['all_class_logits']).sigmoid()
    assert len(p) == n == 19320
    eligibility = eligible_centers(boxes,centers,parameters['stride'][1],parameters['eps'])
    id_lookup = torch.full((n,),-1,dtype=torch.int64)
    id_lookup[ids] = torch.arange(len(ids))
    gt_index, anchor_index = eligibility.nonzero(as_tuple=True)
    assert bool((id_lookup[anchor_index] >= 0).all())
    dense_quality = torch.zeros((g,n),dtype=torch.float32)
    dense_alignment = torch.zeros_like(dense_quality)
    sigmas_t = torch.tensor(sigmas,dtype=torch.float32)
    c, o, quality = quality_components(boxes[gt_index],torch.tensor(primitive['pred_boxes'])[id_lookup[anchor_index]],
        points[gt_index],torch.tensor(primitive['pred_points'])[id_lookup[anchor_index]],sigmas_t,parameters['eps'])
    alignment = p[anchor_index].pow(parameters['alpha'])*quality.pow(parameters['beta'])
    dense_quality[gt_index,anchor_index] = quality
    dense_alignment[gt_index,anchor_index] = alignment
    if g:
        # Dense zero values outside eligibility are retained for exact native top-k ties.
        selected = torch.topk(dense_alignment,parameters['topk'],dim=-1,largest=True).indices
        before = torch.zeros((g,n),dtype=torch.int8)
        before.scatter_add_(-1,selected,torch.ones_like(selected,dtype=torch.int8))
        before.masked_fill_(before > 1,0)
        before *= eligibility
        owner_selection = before.clone()
        conflicts = owner_selection.sum(0) > 1
        max_owner = dense_quality.max(0).indices
        owner_selection[:,conflicts] = 0
        owner_selection[max_owner[conflicts],conflicts] = 1
        if parameters['topk2'] != parameters['topk']:
            second = torch.topk(dense_alignment*owner_selection,parameters['topk2'],dim=-1,largest=True).indices
            selected_second = torch.zeros_like(owner_selection)
            selected_second.scatter_(-1,second,1)
            owner_selection *= selected_second
        foreground, owners = owner_selection.max(0)
        weighted_alignment = dense_alignment*owner_selection
        max_alignment = weighted_alignment.amax(-1,keepdim=True)
        max_quality = (dense_quality*owner_selection).amax(-1,keepdim=True)
        weighted_alignment.mul_(max_quality).div_(max_alignment+parameters['eps'])
        q = weighted_alignment.amax(0)*foreground
    else:
        before = torch.zeros((0,n),dtype=torch.int8)
        owner_selection = before.clone()
        foreground = torch.zeros(n,dtype=torch.int8)
        owners = torch.zeros(n,dtype=torch.int64)
        q = torch.zeros(n)
        max_alignment = max_quality = torch.zeros((0,1))
    return {'centers':centers,'strides':strides,'p':p,'q':q,'eligible':eligibility,
        'preconflict':before.bool(),'final_mask':owner_selection.bool(),'foreground':foreground.bool(),'owners':owners,
        'pair_gt':gt_index,'pair_anchor':anchor_index,'pair_ciou':c,'pair_oks':o,'pair_quality':quality,
        'alignment':dense_alignment,'max_alignment':max_alignment[:,0],'max_quality':max_quality[:,0],
        'normalizer':q.sum().clamp(min=1),'retained_ids':ids,'retained_lookup':id_lookup}


def gradient_components(assigned_rows, c_value):
    pred = torch.tensor([r['pred_bbox_xyxy_input_px'] for r in assigned_rows],dtype=torch.float64,requires_grad=True)
    target = torch.tensor([r['target_bbox_xyxy_input_px'] for r in assigned_rows],dtype=torch.float64)
    stride = torch.tensor([r['stride_px'] for r in assigned_rows],dtype=torch.float64)[:,None]
    hw = torch.tensor([r['input_hw'] for r in assigned_rows],dtype=torch.float64)
    qz = torch.tensor([r['q']/r['target_scores_sum'] for r in assigned_rows],dtype=torch.float64)
    errors = pred-target
    ciou_loss = 1-ciou(pred/stride,target/stride)
    norm = torch.stack([hw[:,1],hw[:,0],hw[:,1],hw[:,0]],-1)
    l1 = (errors.abs()/norm).mean(-1)
    distance = errors.norm(dim=-1)/math.sqrt(2)
    nwd = -torch.expm1(-distance/c_value)
    values = [7.5*qz*ciou_loss,1.5*qz*l1,7.5*qz*nwd]
    gradients = [torch.autograd.grad(v.sum(),pred,retain_graph=i<2)[0] for i,v in enumerate(values)]
    # The NWD derivative is also calculated analytically, independent of autograd.
    analytic = torch.zeros_like(pred)
    nonzero = distance.detach() > 0
    radius = distance.detach()[nonzero]
    analytic[nonzero] = (7.5*qz[nonzero]*torch.exp(-radius/c_value)/(2*c_value*radius))[:,None]*errors.detach()[nonzero]
    assert torch.allclose(gradients[2],analytic,atol=1e-12,rtol=1e-10)
    return {'ciou_loss':ciou_loss.detach(),'normalized_l1':l1.detach(),'nwd_loss':nwd.detach(),
        'distance':distance.detach(),'errors':errors.detach(),'components':gradients,
        'native_value':(values[0]+values[1]).detach(),
        'mixture_value':(.5*values[0]+.5*values[2]+values[1]).detach(),
        'native_gradient':(gradients[0]+gradients[1]).detach(),
        'mixture_gradient':(.5*gradients[0]+.5*gradients[2]+gradients[1]).detach()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path)
    parser.add_argument('--source-root',type=Path,default=Path(__file__).resolve().parent/'dl')
    parser.add_argument('--receipt',type=Path)
    args = parser.parse_args()
    if not args.results:
        parser.error('The completed diagnostic archive is required. No verification is claimed before execution.')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    checks = Checks()
    archive_bytes = args.results.read_bytes()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        assert archive.testzip() is None
        members = {name: archive.read(name) for name in archive.namelist()}
    def document(name):
        data = members[name]
        return json.loads(gzip.decompress(data) if name.endswith('.gz') else data)
    receipt = document('package-validation.json')
    assert set(members) == set(receipt['files']) | {'package-validation.json'}
    for name, identity in receipt['files'].items():
        assert len(members[name]) == identity['bytes'] and sha(members[name]) == identity['sha256']
        checks.counts['archive_member_integrity'] += 1
    plan = document('plan.json')
    summary = document('summary.json')
    protocol = document('protocol.json')
    assert summary['completed'] is True and summary['source']['commit'] == receipt['source_commit']
    assert summary['protocol'] == protocol == plan['protocol']
    assert summary['counts'] == {'training':137,'development':20}
    assert summary['invariants']['image_forwards'] == 157
    assert summary['invariants']['parameter_and_buffer_sha256_before'] == summary['invariants']['parameter_and_buffer_sha256_after']
    images = document('images.json')
    targets = document('targets.json.gz')
    assigned = document('assigned-boxes.json.gz')
    case_rows = document('case-anchors.json.gz')
    assert len(images) == 314 and len(targets) == 8884
    target_groups = defaultdict(list)
    for target in targets:
        target_groups[target['split'],target['image_id'],target['branch']].append(target)
    assigned_groups = defaultdict(list)
    for row in assigned:
        assigned_groups[row['split'],row['image_id']].append(row)
    case_groups = defaultdict(list)
    for row in case_rows:
        case_groups[row['split'],row['image_id']].append(row)
    primitives = np.load(io.BytesIO(members['assignment-primitives.npz']),allow_pickle=False)
    for image in images:
        key = image['split'],image['image_id'],image['branch']
        prefix = '/'.join(key)+'/'
        primitive = {name[len(prefix):]:primitives[name] for name in primitives.files if name.startswith(prefix)}
        derived = reconstruct_assignment(primitive,image['assigner_parameters'],image['oks_sigmas'],image['input_hw'])
        ids = derived['retained_ids']
        checks.exact(derived['foreground'][ids],primitive['foreground'],'native_foreground')
        checks.exact(derived['owners'][ids],primitive['owner_indices'],'native_owner')
        checks.exact(derived['q'][ids],primitive['q'],'native_q')
        checks.exact(derived['p'][ids],primitive['p'],'native_p')
        checks.exact(derived['centers'][ids],primitive['centers'],'anchor_centers')
        checks.exact(derived['strides'][ids],primitive['strides'],'anchor_strides')
        checks.close(derived['normalizer'],image['normalizer'],'image_normalizer',atol=0,rtol=0)
        assert int(derived['foreground'].sum()) == image['native_foreground']
        target_order = sorted(target_groups[key],key=lambda r:r['source_row'])
        assert len(target_order) == image['source_targets']
        for g,target in enumerate(target_order):
            assert target['eligible_count'] == int(derived['eligible'][g].sum())
            assert target['surviving_count'] == int(derived['final_mask'][g].sum())
            checks.close(target['postconflict_alignment_max'],derived['max_alignment'][g],'target_alignment_max',atol=0,rtol=0)
            checks.close(target['postconflict_quality_max'],derived['max_quality'][g],'target_quality_max',atol=0,rtol=0)
            checks.counts['target_assignment'] += 1
        if image['branch'] == 'one2many':
            local_assigned = assigned_groups[key[:2]]
            assert len(local_assigned) == int(derived['foreground'].sum())
            for row in local_assigned + case_groups[key[:2]]:
                a = row['anchor_index'];local = int(derived['retained_lookup'][a])
                assert local >= 0
                fg = bool(derived['foreground'][a]);owner = int(derived['owners'][a]) if fg else None
                assert row['foreground'] == fg
                assert row['owner_target_id'] == (target_order[owner]['target_id'] if fg else None)
                checks.close(row['q'],derived['q'][a],'record_q',atol=0,rtol=0)
                checks.close(row['p'],derived['p'][a],'record_p',atol=0,rtol=0)
                checks.close(row['pred_bbox_xyxy_input_px'],primitive['pred_boxes'][local],'record_box',atol=0,rtol=0)
                if fg:
                    checks.close(row['target_bbox_xyxy_input_px'],primitive['gt_boxes'][owner],'record_owner_box',atol=0,rtol=0)
                checks.close(row['conditional_BCE_logit_gradient'],.5*(row['p']-row['q'])/image['normalizer'],'record_class_gradient',atol=1e-15,rtol=1e-12)
        if checks.counts['native_q'] % 50 == 0:
            print('Independent assignments',checks.counts['native_q'],'/314',flush=True)
    primitives.close()
    training = document('training-boxes.json')['rows']
    assert len(training) == 3784 and len({(r['image_id'],r['target_id']) for r in training}) == 3784
    c_value = math.fsum(math.sqrt((r['bbox_xyxy_input_px'][2]-r['bbox_xyxy_input_px'][0])*(r['bbox_xyxy_input_px'][3]-r['bbox_xyxy_input_px'][1])) for r in training)/len(training)
    gradient_summary = document('box-gradients/summary.json')
    checks.close(c_value,gradient_summary['training_scale']['C_px'],'training_NWD_scale',atol=1e-12,rtol=1e-12)
    gradients = document('box-gradients/assigned-gradients.json.gz')['rows']
    assert len(gradients) == len(assigned)
    gradient_lookup = {}
    for start in range(0,len(assigned),4096):
        batch = assigned[start:start+4096]
        derived = gradient_components(batch,c_value)
        for i,(source,row) in enumerate(zip(batch,gradients[start:start+4096])):
            key = source['split'],source['image_id'],source['anchor_index']
            assert key == (row['split'],row['image_id'],row['anchor_index'])
            assert row['q'] == source['q'] and row['target_id'] == source['target_id']
            for name,field in [('ciou_loss','ciou_loss'),('normalized_l1','normalized_l1'),('nwd_loss','nwd_loss'),('W2_px','distance'),('edge_error_px','errors')]:
                checks.close(row[name],derived[field][i].detach(),name,atol=1e-12,rtol=1e-10)
            for j,component in enumerate(('ciou','l1','nwd')):
                checks.close(row['weighted_component_gradients_xyxy'][component],derived['components'][j][i].detach(),'component_'+component,atol=1e-12,rtol=1e-10)
            error = derived['errors'][i].numpy();error_norm=np.linalg.norm(error)
            for arm in ('native','mixture'):
                grad = derived[arm+'_gradient'][i].numpy();norm=np.linalg.norm(grad)
                checks.close(row[arm]['gradient_xyxy_input_px'],grad,arm+'_gradient',atol=1e-12,rtol=1e-10)
                checks.close(row[arm]['weighted_loss'],derived[arm+'_value'][i].detach(),arm+'_value',atol=1e-12,rtol=1e-10)
                projection=np.dot(grad,error)/error_norm if error_norm else 0.
                checks.close(row[arm]['corrective_projection'],projection,arm+'_projection',atol=1e-12,rtol=1e-10)
                checks.close(row[arm]['gradient_l2'],norm,arm+'_norm',atol=1e-12,rtol=1e-10)
            gradient_lookup[key] = row
    cases = document('box-gradients/case-gradients.json.gz')['rows']
    assert len(cases) == len(case_rows)
    for row,source in zip(cases,case_rows):
        assert row['case_id'] == source['case_id'] and row['anchor_role'] == source['anchor_role']
        owner = gradient_lookup.get((source['split'],source['image_id'],source['anchor_index']))
        for arm in ('native','mixture'):
            grad = np.array(owner[arm]['gradient_xyxy_input_px'] if owner else [0.]*4)
            checks.close(row[arm]['gradient_xyxy_input_px'],grad,'case_owner_gradient',atol=0,rtol=0)
            reference = source['descriptive_reference_bbox_xyxy_input_px']
            if reference is None:
                assert row[arm]['corrective_projection'] is None
            else:
                error=np.array(source['pred_bbox_xyxy_input_px'])-reference
                projection=np.dot(grad,error)/np.linalg.norm(error) if np.linalg.norm(error) else 0.
                checks.close(row[arm]['corrective_projection'],projection,'case_reference_projection',atol=1e-12,rtol=1e-10)
        checks.counts['case_owner_and_projection'] += 1
    assert len({r['case_id'] for r in cases if r['case_kind']=='miss'})==18
    assert len({r['case_id'] for r in cases if r['case_kind']=='unmatched'})==50
    result={'schema':'current-assignment-r74-independent-validation-v1','status':'passed',
        'archive':{'filename':args.results.name,'bytes':len(archive_bytes),'sha256':sha(archive_bytes),'members':len(members)},
        'source_commit':receipt['source_commit'],'assignment_branch_images':len(images),'assignment_target_rows':len(targets),
        'box_gradient_anchors':len(assigned),'case_anchor_rows':len(cases),'checks':dict(checks.counts),
        'maximum_absolute_errors':dict(checks.errors),'formulas':NATIVE_FORMULAS,
        'model_forward_calls':0,'optimizer_updates':0,'imports_project_or_ultralytics_implementation':False,
        'verifier_sha256':sha(Path(__file__).read_bytes()),'C_training_px':c_value,
        'limits':['Native sources and exact inputs are bound by the archived runtime/source receipt.',
                  'This verifier checks archived assignment arithmetic and box-coordinate gradients, not historical training or new recognition accuracy.',
                  'Notebook execution and no-parameter-change statements are execution invariants in the original archive, not independently replayed forwards.']}
    if args.receipt:
        args.receipt.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result,indent=2,sort_keys=True))


if __name__ == '__main__':
    main()

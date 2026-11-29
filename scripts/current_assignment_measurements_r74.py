#!/usr/bin/env python3
"""Native assignment observations for the fixed R74 checkpoint snapshot."""
from collections import defaultdict
import hashlib
import math
from types import MethodType

import audit_score_assignment_r65 as previous

need, stats = previous.need, previous.stats


def nominal_targets(text, image_id):
    rows = []
    for index, line in enumerate(line for line in text.splitlines() if line.strip()):
        value = list(map(float, line.split()))
        need(len(value) == 11 and value[0] == 0, "Unexpected pose label row")
        cx, cy, width, height = value[1:5]
        box = [(cx-width/2)*1280, (cy-height/2)*720, (cx+width/2)*1280, (cy+height/2)*720]
        points = [[value[5+3*k]*1280, value[6+3*k]*720, value[7+3*k]] for k in range(2)]
        known = [k for k in range(2) if points[k][2] > 0]
        borders = [name for name, v, edge in zip(("left", "top", "right", "bottom"), box, (0,0,1280,720)) if abs(v-edge) <= 1e-4]
        rows.append({"image_id": image_id, "target_id": f"{image_id}/R{index+1:03d}", "source_row": index+1,
                     "bbox_xyxy_original_px": box, "bbox_xyxy_input_px": [box[0], box[1]+8, box[2], box[3]+8],
                     "keypoints_original_px": points, "known_corners": len(known),
                     "known_corner_side": ("left", "right")[known[0]] if len(known) == 1 else None,
                     "frame_border_contact": borders, "width_px": box[2]-box[0], "height_px": box[3]-box[1]})
    return rows


def observe(branch, pred, batch):
    """Observe native calls, then independently reconstruct their normalized q."""
    import torch
    args, extra, strides = previous.assignment_inputs(branch, pred, batch)
    guard = previous.native_input_guard(branch, pred, batch, args, extra)
    captured = {}
    original = branch.assigner.get_pos_mask
    def capture(this, *pos_args, **kwargs):
        result = original(*pos_args, **kwargs)
        captured["alignment"] = result[1].detach().cpu().clone()
        captured["quality_matrix"] = result[2].detach().cpu().clone()
        return result
    branch.assigner.get_pos_mask = MethodType(capture, branch.assigner)
    try:
        data = previous.observe_assignment(branch.assigner, args, extra, box_only=False, guard=guard)
    finally:
        branch.assigner.get_pos_mask = original
    g, n = data["eligible"].shape
    final_mask = torch.zeros((1,g,n), dtype=data["p"].dtype)
    owned = data["fg"].nonzero().flatten()
    if g:
        final_mask[0, data["gt"][owned], owned] = 1
        alignment = captured["alignment"].clone()
        alignment *= final_mask
        alignment_max = alignment.amax(-1, keepdim=True)
        quality = captured["quality_matrix"].clone()
        quality *= final_mask
        quality_max = quality.amax(-1, keepdim=True)
        alignment.mul_(quality_max).div_(alignment_max + branch.assigner.eps)
        reconstructed = alignment.amax(-2)[0]
        need(torch.equal(reconstructed, data["q"]), "Independent native normalized q differs")
        data.update(alignment=captured["alignment"][0], alignment_max=alignment_max[0,:,0], quality_max=quality_max[0,:,0])
    else:
        need(not bool(data["q"].any()) and not bool(data["fg"].any()), "Empty image received positive targets")
        data.update(alignment=torch.zeros((0,n)), alignment_max=torch.zeros(0), quality_max=torch.zeros(0))
    data.update(logits=pred["scores"][0,0].detach().cpu(), pred_boxes=args[1][0].cpu(),
                pred_points=extra["pd_kpts"][0].cpu(),
                point_probability=pred["kpts"][0].permute(1,0).reshape(-1,2,3)[...,2].detach().sigmoid().cpu(),
                pred_dist=pred["boxes"][0].permute(1,0).detach().cpu(), strides=strides[:,0].cpu(),
                normalizer=float(data["q"].sum().clamp(min=1)), input_hw=list(batch["img"].shape[-2:]),
                alpha=float(branch.assigner.alpha), beta=float(branch.assigner.beta), eps=float(branch.assigner.eps),
                sigmas=branch.assigner.sigmas.detach().cpu().tolist(), native_class_gain=float(branch.hyp.cls))
    need(data["pred_dist"].shape == (19320,4), "Expected native reg_max=1 ltrb channels")
    need(getattr(branch, "class_weights", None) is None, "Unexpected class weighting")
    data["component"] = {(int(gt),int(anchor)): i for i,(gt,anchor) in enumerate(zip(data["indices"][1],data["indices"][2]))}
    return data


def pair_components(data, g, anchor):
    index = data["component"].get((g,anchor))
    if index is None:
        return {"pair_evaluated_for_assignment": False, "ciou_clamped": None, "oks_known_only": None,
                "assignment_quality": 0.0, "alignment": 0.0}
    known = bool((data["points"][g,:,2] > 0).any())
    return {"pair_evaluated_for_assignment": True, "ciou_clamped": float(data["ciou"][index]),
            "oks_known_only": float(data["oks"][index]) if known else None,
            "assignment_quality": float(data["quality"][index]), "alignment": float(data["alignment"][g,anchor])}


def anchor_record(data, anchor, split, identity, nominal):
    foreground = bool(data["fg"][anchor])
    owner = int(data["gt"][anchor]) if foreground else None
    target = nominal[owner] if owner is not None else None
    p, q = float(data["p"][anchor]), float(data["q"][anchor])
    box = data["pred_boxes"][anchor].tolist()
    row = {"split": split, "image_id": identity, "anchor_index": int(anchor),
           "foreground": foreground, "owner_target_id": target["target_id"] if target else None,
           "target_id": target["target_id"] if target else None, "source_row": owner+1 if owner is not None else None,
           "known_corners": target["known_corners"] if target else None,
           "known_corner_side": target["known_corner_side"] if target else None,
           "pred_bbox_xyxy_input_px": box, "pred_box_positive_extent": box[2]>box[0] and box[3]>box[1],
           "target_bbox_xyxy_input_px": data["boxes"][owner].tolist() if target else None,
           "pred_keypoints_xy_input_px": data["pred_points"][anchor].tolist(),
           "pred_keypoint_probability": data["point_probability"][anchor].tolist(),
           "stride_px": float(data["strides"][anchor]), "anchor_center_xy_input_px": data["centers"][anchor].tolist(),
           "anchor_point_feature": (data["centers"][anchor]/data["strides"][anchor]).tolist(),
           "pred_dist_ltrb_feature": data["pred_dist"][anchor].tolist(), "input_hw": data["input_hw"],
           "p": p, "logit": float(data["logits"][anchor]), "q": q, "target_scores_sum": data["normalizer"],
           "p_minus_q": p-q, "native_class_gain": data["native_class_gain"],
           "conditional_BCE_logit_gradient": data["native_class_gain"]*(p-q)/data["normalizer"],
           "native_box_gain": 7.5, "native_aux_gain": 1.5,
           "owner_components": pair_components(data,owner,anchor) if target else None}
    return row


def target_records(data, split, identity, branch_name, nominal, baseline):
    rows = previous.target_records(data, data["strides"][:,None], identity, "current", branch_name, "native")
    for g,row in enumerate(rows):
        row.update(split=split, target_id=nominal[g]["target_id"], known_corner_side=nominal[g]["known_corner_side"],
                   nominal_bbox_xyxy_original_px=nominal[g]["bbox_xyxy_original_px"],
                   frame_border_contact=nominal[g]["frame_border_contact"],
                   target_keypoints_input_px=data["points"][g].tolist(),
                   postconflict_alignment_max=float(data["alignment_max"][g]),
                   postconflict_quality_max=float(data["quality_max"][g]), target_scores_sum=data["normalizer"],
                   baseline=baseline.get(nominal[g]["target_id"]) if split=="development" else None)
        for anchor in row["anchors"]:
            a = anchor["anchor_index"]
            anchor.update(logit=float(data["logits"][a]), alignment=float(data["alignment"][g,a]),
                          actual_foreground=bool(data["fg"][a]),
                          actual_owner_target_id=nominal[int(data["gt"][a])]["target_id"] if data["fg"][a] else None,
                          actual_owner_q=float(data["q"][a]),
                          conditional_BCE_logit_gradient=data["native_class_gain"]*(float(data["p"][a])-float(data["q"][a]))/data["normalizer"])
        owned=[a for a in row["anchors"] if a["surviving"]]
        row["assigned_score_summary"]={name:stats(a[name] for a in owned) for name in ("p","q","p_minus_q")}
        row["assigned_max_p"]=max((a["p"] for a in owned),default=None)
        row["assigned_max_q"]=max((a["q"] for a in owned),default=None)
        row["assigned_mean_p"]=row["assigned_score_summary"]["p"]["mean"]
        row["assigned_mean_q"]=row["assigned_score_summary"]["q"]["mean"]
    return rows


def primitives(data, case_indices):
    """Exact primitives for every eligible anchor, every owner, and fixed cases."""
    import numpy as np
    import torch
    selected = data["eligible"].any(0) | data["fg"]
    if case_indices:
        selected[torch.tensor(sorted(set(case_indices)))] = True
    ids = selected.nonzero().flatten()
    arrays = {"anchor_indices": ids.numpy().astype(np.int32),
              "all_class_logits": data["logits"].numpy(),
              "gt_boxes": data["boxes"].numpy(), "gt_points": data["points"].numpy()}
    for key, field in (("p","p"),("q","q"),("foreground","fg"),("owner_indices","gt"),
                       ("pred_boxes","pred_boxes"),("pred_points","pred_points"),("point_probability","point_probability"),
                       ("pred_dist_ltrb_feature","pred_dist"),("centers","centers"),("strides","strides")):
        arrays[key] = data[field][ids].numpy()
    return arrays


def image_record(data, split, identity, branch_name, branch, input_hash):
    import torch
    import torch.nn.functional as functional
    residual = data["p"]-data["q"]
    bce = functional.binary_cross_entropy_with_logits(data["logits"],data["q"],reduction="none")
    foreground = data["fg"]
    return {"split":split, "image_id":identity, "branch":branch_name,
            "source_targets":len(data["boxes"]), "raw_anchors":len(data["p"]),
            "input_hw":data["input_hw"], "input_tensor_sha256":input_hash,
            "native_foreground":int(foreground.sum()), "normalizer":data["normalizer"],
            "native_input_and_returned_assignment_exact":True,"normalized_q_reconstruction_exact":True,
            "known_corner_counts":{str(k):int(((data["points"][...,2]>0).sum(-1)==k).sum()) for k in (0,1,2)},
            "assigner_parameters":{k:getattr(branch.assigner,k) for k in ("topk","topk2","num_classes","alpha","beta","stride","eps")},
            "oks_sigmas":data["sigmas"], "native_class_gain":data["native_class_gain"],
            "foreground_p":stats(data["p"][foreground]),"foreground_q":stats(data["q"][foreground]),
            "background_p":stats(data["p"][~foreground]),
            "conditional_BCE_residual_foreground":stats(residual[foreground]),
            "conditional_BCE_residual_background":stats(residual[~foreground]),
            "class_BCE_sum":float(bce.sum()),
            "class_BCE_normalized_with_gain":float(bce.sum()/data["normalizer"]*data["native_class_gain"])}


def box_iou(first, second):
    x1,y1 = max(first[0],second[0]),max(first[1],second[1])
    x2,y2 = min(first[2],second[2]),min(first[3],second[3])
    intersection=max(x2-x1,0)*max(y2-y1,0)
    return intersection/max((first[2]-first[0])*(first[3]-first[1])+(second[2]-second[0])*(second[3]-second[1])-intersection,1e-12)


def descriptive_components(data, anchor, target):
    """Pair measurements even when this target does not own/qualify the anchor."""
    import torch
    from ultralytics.utils.metrics import bbox_iou
    box=torch.tensor(target["bbox_xyxy_input_px"],dtype=torch.float32)
    pred=data["pred_boxes"][anchor]
    ciou=float(bbox_iou(box[None],pred[None],xywh=False,CIoU=True).squeeze().clamp(min=0))
    points=torch.tensor([[p[0],p[1]+8,p[2]] for p in target["keypoints_original_px"]],dtype=torch.float32)
    visible=points[:,2]>0
    area=(box[2:]-box[:2]).prod()*.53
    distance=(data["pred_points"][anchor].float()-points[:,:2]).pow(2).sum(-1)
    sigma=torch.tensor(data["sigmas"],dtype=torch.float32)
    oks=float(((-distance/((2*sigma).pow(2)*(area+data["eps"])*2)).exp()*visible).sum()/visible.sum().clamp(min=1)) if visible.any() else None
    original=pred.tolist();original=[max(0,min(1280,original[0])),max(0,min(720,original[1]-8)),max(0,min(1280,original[2])),max(0,min(720,original[3]-8))]
    offsets=[p-t for p,t in zip(original,target["bbox_xyxy_original_px"])]
    raw_errors=[float(distance[i].sqrt()) if visible[i] else None for i in range(2)]
    return {"ciou_clamped":ciou,"oks_known_only":oks,"mixed_quality":(ciou+oks)/2 if oks is not None else ciou,
            "original_clipped_bbox_xyxy":original,"reference_iou":box_iou(original,target["bbox_xyxy_original_px"]),
            "edge_offsets_ltrb_px":offsets,"width_ratio":(original[2]-original[0])/target["width_px"],
            "raw_known_corner_error_px":raw_errors,
            "descriptive_only_not_native_assignment_component":True}


def case_record(data, selection, split, identity, nominal):
    a=selection["anchor_index"]
    row=anchor_record(data,a,split,identity,nominal)
    row.update({k:v for k,v in selection.items() if k!="anchor_index"})
    target=next((r for r in nominal if r["target_id"]==selection["descriptive_reference_id"]),None)
    row.update(descriptive_reference_bbox_xyxy_input_px=target["bbox_xyxy_input_px"] if target else None,
               descriptive_known_corners=target["known_corners"] if target else None,
               descriptive_known_corner_side=target["known_corner_side"] if target else None,
               descriptive_frame_border_contact=target["frame_border_contact"] if target else None,
               descriptive_components=descriptive_components(data,a,target) if target else None)
    return row


def continuity(data, saved, input_hash, trace, identity):
    import numpy as np
    # Saved R69 is fused ordinary one2many inference in xywh. This snapshot is unfused.
    old=saved[0].T
    old_boxes=np.concatenate((old[:,:2]-old[:,2:4]/2,old[:,:2]+old[:,2:4]/2),axis=1)
    old_points=old[:,5:].reshape(-1,2,3)
    need(list(saved.shape)==[1,11,19320] and input_hash==trace["input_tensor_sha256"],"Development input identity differs from R69")
    differences={"box_input_px":np.abs(data["pred_boxes"].numpy()-old_boxes),
                 "keypoint_input_px":np.abs(data["pred_points"].numpy()-old_points[:,:,:2]),
                 "class_probability":np.abs(data["p"].numpy()-old[:,4]),
                 "keypoint_probability":np.abs(data["point_probability"].numpy()-old_points[:,:,2])}
    return {"image_id":identity,"input_tensor_sha256":input_hash,"input_tensor_exact_R69":True,
            "anchor_lattice_same":True,"current_model_mode":"eval unfused FP32","R69_model_mode":"eval fused FP32",
            "differences":{k:{"max_abs":float(v.max()),"mean_abs":float(v.mean()),"exact":bool(np.array_equal(v,np.zeros_like(v)))} for k,v in differences.items()}}


def summary_groups(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row["split"],row["branch"],row["known_corners"],bool(row["frame_border_contact"])].append(row)
    output=[]
    for (split,branch,known,border),values in sorted(groups.items()):
        anchors=[a for r in values for a in r["anchors"] if a["surviving"]]
        output.append({"split":split,"branch":branch,"known_corners":known,"frame_border_contact":border,
                       "targets":len(values),"without_eligible_center":sum(not r["eligible_count"] for r in values),
                       "without_assignment":sum(not r["surviving_count"] for r in values),
                       "assigned_all_q_zero":sum(bool(r["surviving_count"]) and r["surviving_count"]==r["foreground_zero_q_count"] for r in values),
                       "assigned_anchors":len(anchors),
                       "target_level_summaries":{k:stats(r[k] for r in values if r[k] is not None) for k in
                                                 ("assigned_max_p","assigned_max_q","assigned_mean_p","assigned_mean_q")},
                       **{k:stats(a[k] for a in anchors if a[k] is not None) for k in ("p","q","p_minus_q","ciou_clamped","oks_known_only","assignment_quality")}})
    return output


def synthetic_preflight():
    """Exercise this observer on native criteria without loading a checkpoint."""
    import torch
    from types import SimpleNamespace
    from ultralytics.utils.loss import PoseLoss26
    class FixtureModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fixture_parameter=torch.nn.Parameter(torch.zeros(1),requires_grad=False)
            self.model=[SimpleNamespace(stride=torch.tensor([8.,16.,32.]),nc=1,reg_max=1,kpt_shape=[2,3])]
            self.args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5,pose=12.,kobj=1.)
    fixture=FixtureModel()
    pred={"scores":torch.linspace(-6.,1.,19320).reshape(1,1,-1),"boxes":torch.full((1,4,19320),2.),
          "kpts":torch.zeros((1,6,19320)),"feats":[torch.zeros((1,1,h,w)) for h,w in ((92,160),(46,80),(23,40))]}
    pred["kpts"][:,2::3]=2.
    labels="\n".join(("0 .11 .15 .06 .04 0 0 0 0 0 0",
                      "0 .12 .15 .06 .04 .09 .17 2 0 0 0",
                      "0 .24 .15 .06 .04 .21 .17 2 .27 .17 2"))
    nominal=nominal_targets(labels,"synthetic")
    gt=torch.tensor([r["bbox_xyxy_input_px"] for r in nominal],dtype=torch.float32)
    xywh=torch.cat(((gt[:,:2]+gt[:,2:])/2,gt[:,2:]-gt[:,:2]),1)/torch.tensor([1280.,736.,1280.,736.])
    keypoints=torch.tensor([[[p[0]/1280,(p[1]+8)/736,p[2]] for p in r["keypoints_original_px"]] for r in nominal])
    batch={"img":torch.zeros((1,3,736,1280)),"batch_idx":torch.zeros(3),"cls":torch.zeros((3,1)),"bboxes":xywh,"keypoints":keypoints}
    checks=[]
    with torch.inference_mode():
        for name,topk,topk2 in (("one2many",10,None),("one2one",7,1)):
            branch=PoseLoss26(fixture,tal_topk=topk,tal_topk2=topk2)
            data=observe(branch,pred,batch)
            records=target_records(data,"training","synthetic",name,nominal,{})
            need([r["known_corners"] for r in records]==[0,1,2] and all(r["surviving_count"] for r in records),"Synthetic target coverage differs")
            cached=primitives(data,[])
            need(len(cached["all_class_logits"])==19320 and len(cached["anchor_indices"])>=int(data["fg"].sum()),"Primitive cache omitted a required anchor")
            empty={**batch,"batch_idx":torch.zeros(0),"cls":torch.zeros((0,1)),"bboxes":torch.zeros((0,4)),"keypoints":torch.zeros((0,2,3))}
            none=observe(branch,pred,empty)
            need(not bool(none["fg"].any()) and not bool(none["q"].any()),"Synthetic empty image acquired supervision")
            checks.append({"branch":name,"known_groups":[0,1,2],"empty_guard":True,"native_inputs_exact":True,"normalized_q_exact":True})
    need(fixture.fixture_parameter.grad is None,"Fixture produced a model gradient")
    return {"checkpoint_loaded":False,"image_forwards":0,"checks":checks}

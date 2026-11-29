#!/usr/bin/env python3
"""Prepared R84: native assignments and logit gradients for four checkpoints.

Reuse the R74 observer and R83 objective derivatives. No optimizer or training.
"""
import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import importlib.metadata as md
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from zipfile import ZipFile

sys.dont_write_bytecode = True
import numpy as np
import audit_current_assignment_r74 as old
import audit_score_assignment_r65 as native
import current_assignment_measurements_r74 as observe
import replay_classification_gradients_r83 as gradients
import run_intensity_probe_r78 as current
from run_training_label_comparison_r61 import checked, digest, encoded, frozen, need, sha, write_zip

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "baomai-classification-gradients-r84"
EVIDENCE = "docs/thesis/evidence/classification-gradients-r84"
R82 = "docs/thesis/evidence/current-proposals-r82-return"
R82_COMMIT = "1c186ac100ea43c9d0b1c758df2659d670c1b653"
R82_ARCHIVE_SHA = "71da8b08748dfbf694d32a64c7554e808d1981d8f9ac8bf8654a4e826da3d522"
KEYS = tuple(name+"_"+arm for name in current.RETURNS for arm in current.ARMS)
BRANCHES = ("one2many", "one2one")


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def frozen_json(path, value):
    data = encoded(value)
    frozen(path, gzip.compress(data, mtime=0) if str(path).endswith(".gz") else data)


def freeze_protocol():
    """Authoring only: bind selectors to the final independently verified R82."""
    folder = ROOT/R82
    receipt = read(folder/"independent-validation.json")
    need(receipt["status"] == "passed" and receipt["source_commit"] == R82_COMMIT and receipt["archive_sha256"] == R82_ARCHIVE_SHA, "Final independent R82 verification required")
    names = ("source.json", "summary.json", "misses.json.gz", "reference-cases.json.gz", "traces.json.gz", "native-predictions.json.gz", "duplicate-competitions.json.gz", "independent-validation.json")
    bindings = {name: sha(folder/name) for name in names}
    misses, refs, traces, predictions, duplicates = (read(folder/name) for name in names[2:7])
    matched = defaultdict(set)
    for row in refs:
        if row["matched_anchor_index"] is not None:
            matched[row["checkpoint"], row["image"]].add(row["matched_anchor_index"])
    duplicate_ids = {(r["checkpoint"], r["image"], r["anchor_index"]) for r in duplicates}
    selections, unavailable = [], []
    for row in misses:
        for role, field in (("best_iou", "best_geometry_candidate"), ("highest_eligible_score", "highest_confidence_eligible_candidate")):
            common = {"checkpoint": row["checkpoint"], "image_id": row["image"], "case_kind": "miss", "case_id": row["reference_id"], "anchor_role": role,
                      "descriptive_reference_id": row["reference_id"].removeprefix("r73/"), "saved_status": row["stage"]}
            value = row[field]
            if value is None:
                unavailable.append({**common, "anchor_index": None}); continue
            selections.append({**common, "anchor_index": value["anchor_index"], "saved_prediction": value["prediction"], "saved_reference_iou": value["reference_iou"]})
    for key in KEYS:
        for image, trace in sorted(traces[key].items()):
            native_map = dict(zip(trace["native_anchor_indices"], predictions[key][image]))
            for index in trace["postclip_anchor_indices"]:
                if index in matched[key, image]: continue
                selections.append({"checkpoint": key, "image_id": image, "case_kind": "unmatched", "case_id": f"{key}/{image}/A{index:05d}", "anchor_role": "retained_output", "anchor_index": index,
                                   "descriptive_reference_id": None, "saved_prediction": native_map[index],
                                   "saved_status": "duplicate" if (key, image, index) in duplicate_ids else "other_extra"})
    source = read(folder/"source.json")
    need(source["commit"] == R82_COMMIT and len(misses) == 65 and sum(s["case_kind"] == "unmatched" for s in selections) == 203, "R82 selector inventory differs")
    result = {"schema": "classification-selectors-r84-v1", "r82_source_commit": R82_COMMIT, "r82_archive_sha256": R82_ARCHIVE_SHA,
              "r82_evidence_sha256": bindings, "selection": "All fixed R82 miss best-geometry/highest-eligible-score roles and all203 final unmatched anchor IDs; no outcome-dependent reselection.",
              "input_tensor_sha256": {k: {im: t["input_tensor_sha256"] for im, t in traces[k].items()} for k in KEYS},
              "selections": selections, "unavailable_roles": unavailable}
    frozen_json(ROOT/EVIDENCE/"selectors.json", result)
    frozen_json(ROOT/EVIDENCE/"protocol.json", protocol())
    print(json.dumps({"selectors": len(selections), "unavailable_roles": len(unavailable), "full_run_status": "prepared_not_executed"}))


def protocol():
    return {"schema": "classification-gradients-r84-protocol-v1", "status": "prepared_not_executed", "checkpoints": {n+"_"+a: d["models"][a] for n,d in current.RETURNS.items() for a in current.ARMS},
            "selectors_sha256": sha(ROOT/EVIDENCE/"selectors.json"), "r82_source_commit": R82_COMMIT, "r82_archive_sha256": R82_ARCHIVE_SHA,
            "scope": {"checkpoints": 4, "training_images_each": 137, "training_fronts_each": 3784, "training_empty_each": 13,
                      "development_images_each": 20, "development_fronts_each": 658, "development_empty_each": 3,
                      "image_forwards": 628, "warmup_forwards": 0, "branches_per_forward": 2, "branch_image_observations": 1256, "target_records": 35536},
            "runtime": {"device": "cpu", "precision": "float32", "torch_threads": 2, "torch_interop_threads": 1, "model": "eval unfused, parameters require_grad=False", "packages": current.PINNED_PACKAGES},
            "inputs": "Exact R76/R77 training137 image/label inventory, corrected R73 development658, original pixels, no augmentation or reflection, native R74 LetterBox736x1280, batch1.",
            "assignment": "Unmodified native PoseLoss26/PoseTaskAlignedAssigner in both branches. R74 observer checks exact native arguments/returned owners and independently reconstructs normalized q.",
            "classification": {k: gradients.PROTOCOL[k] for k in ("native_bce", "qfl_beta2", "varifocal_a075_g2", "normalization", "detachment", "strata", "directions", "branch_weights")},
            "classification_source_sha256": sha(ROOT/"scripts/replay_classification_gradients_r83.py"),
            "case_continuity": "Exact original image/input tensor/anchor identities are required. Compare selected unfused boxes/scores/corners to frozen fused R82 values in the same clipped original-image coordinates and report threshold/status changes; raw unfused coordinates remain stored separately. No bitwise fused/unfused equivalence is assumed. Descriptive nearest reference for extras is computed from frozen R82 output and never used as assignment target.",
            "raw_storage": "One NPZ per checkpoint: all class logits plus exact R74 assignment primitives for every eligible/foreground/fixed-case anchor. Compact records retain native denominators and input hashes. No model weights in output.",
            "validation": "Zero-forward analytical/autograd, clipped-coordinate continuity and native synthetic-assignment preflight; exact image/reference/source hashes; actual forward-hook count628; all frozen state hashes unchanged; exact native FP32 BCE numerator and denominator replay from cached logits/targets, with fixed case ownership and complete image/branch membership; replay gradient summaries without model calls.",
            "source_pins": native.NATIVE_FILES, "training": False, "optimizer_updates": 0, "model_parameter_backwards": 0, "automatic_promotion": False,
            "interpretation": "Frozen unaugmented label-conditioned current-checkpoint snapshot, not stochastic training replay, causal proof, parameter-gradient cancellation or a recognition improvement. Development supervision is reconstructed for diagnosis only. No loss/threshold search or inference network."}


def source_files(root):
    pending = {Path(__file__).name, "build_classification_gradients_r84_notebook.py"}; seen = set()
    while pending:
        name = pending.pop()
        if name in seen: continue
        path = root/"scripts"/name; need(path.is_file(), "Missing dependency: "+name); seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            pending.update(m.split(".")[0]+".py" for m in modules if (root/"scripts"/(m.split(".")[0]+".py")).is_file())
    return {**{"scripts/"+n: sha(root/"scripts"/n) for n in sorted(seen)}, **{EVIDENCE+"/"+n: sha(root/EVIDENCE/n) for n in ("protocol.json", "selectors.json")}}


def source_identity(root, commit, script_sha):
    need(root == ROOT and re.fullmatch("[0-9a-f]{40}", commit or "") and re.fullmatch("[0-9a-f]{64}", script_sha or ""), "Complete published source identities required")
    need(subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip() == commit, "Wrong source commit")
    need(not subprocess.check_output(["git","status","--porcelain","--untracked-files=all"],cwd=root,text=True).strip(), "Changed source preserved; use a clean pinned checkout")
    checked(Path(__file__), script_sha); need(read(root/EVIDENCE/"protocol.json") == protocol(), "Frozen protocol differs")
    return {"commit": commit, "script_sha256": script_sha, "files_sha256": source_files(root)}


def preflight():
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for name, version in current.PINNED_PACKAGES.items(): need(md.version(name) == version, "Runtime package differs: "+name)
    native.native_contract()
    result = observe.synthetic_preflight()
    proof = gradients.verify_autograd([(-2., .7), (2., 0.), (0., .5)])
    q = np.array([0., .7, 0.]); fg = np.array([True, True, False]); known = np.array([0, 1, -1])
    groups = gradients.masks(fg,q,known)
    need(groups["foreground_zero_q"].tolist() == [True,False,False] and groups["unassigned"].tolist() == [False,False,True], "Foreground/positive-target distinction lost")
    fixture = {"p": .3, "pred_bbox_xyxy_input_px": [-2., 6., 1285., 735.],
               "pred_keypoints_xy_input_px": [[-2., 6.], [1285., 735.]],
               "saved_prediction": {"confidence": .3, "bbox_xyxy": [0., 0., 1280., 720.], "keypoints": [[0., 0., .9], [1280., 720., .9]]},
               "descriptive_components": None}
    continuity = case_continuity(fixture)
    need(continuity["box_max_abs_delta"] == 0 and continuity["corner_xy_max_abs_delta"] == 0,
         "Clipping is incorrectly reported as fused/unfused numeric drift")
    fixture["pred_keypoints_xy_input_px"][0] = [1., 8.]
    need(case_continuity(fixture)["corner_xy_max_abs_delta"] == 1., "A real in-image corner shift was hidden")
    return {"status": "passed", "native_observer": result, "autograd": proof, "foreground_zero_q_fixture": True,
            "clipped_coordinate_continuity_fixture": True, "image_forwards": 0, "torch": torch.__version__}


def case_continuity(case):
    """Compare both snapshots after the same original-image clipping as R82."""
    box = np.asarray(case["pred_bbox_xyxy_input_px"], dtype=np.float32).copy()
    box[[1, 3]] -= np.float32(8)
    box[[0, 2]] = np.clip(box[[0, 2]], 0, 1280)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, 720)
    points = np.asarray(case["pred_keypoints_xy_input_px"], dtype=np.float32).copy()
    points[:, 1] -= np.float32(8)
    points[:, 0] = np.clip(points[:, 0], 0, 1280)
    points[:, 1] = np.clip(points[:, 1], 0, 720)
    saved = case["saved_prediction"]
    return {"score_delta": case["p"]-saved["confidence"],
            "box_max_abs_delta": float(np.abs(box-np.asarray(saved["bbox_xyxy"], dtype=np.float32)).max()),
            "corner_xy_max_abs_delta": float(np.abs(points-np.asarray(saved["keypoints"], dtype=np.float32)[:, :2]).max()),
            "coordinate_space": "Both clipped to original1280x720 image; raw unfused input coordinates retained in case record",
            "score_above025_changed": (case["p"]>.25)!=(saved["confidence"]>.25),
            "reference_iou_pass_changed": None if not case["descriptive_components"] or case.get("saved_reference_iou") is None else
                (case["descriptive_components"]["reference_iou"]>=.5)!=(case["saved_reference_iou"]>=.5)}


def prepare(work, cache, source):
    proof = preflight()
    current.prepare(work/"current", cache, source)
    plans = {name: read(work/"current/inputs"/name/"plan.json") for name in current.RETURNS}
    rows = plans["r76"]["roles"]["native_decay"]
    need(all([{k:r[k] for k in ("id","split","image_sha256","label_sha256")} for r in plans[n]["roles"][a]] == [{k:r[k] for k in ("id","split","image_sha256","label_sha256")} for r in rows] for n in current.RETURNS for a in current.ARMS), "Paired training inputs differ")
    reference = read(work/"current/inputs/r73-manifest.json")
    archive = cache/"r76"/f"baomai-branch-schedule-r76-results.zip"
    with ZipFile(archive) as outer:
        labels_payload = outer.read("inputs/training-labels-pr158.zip")
    need(digest(labels_payload) == old.ARCHIVE_SHA, "Training label container differs")
    entries = []
    with ZipFile(io.BytesIO(labels_payload)) as labels:
        for row in sorted(rows, key=lambda r:(r["split"] != "train",r["id"])):
            split = "training" if row["split"] == "train" else "development"
            if split == "training": payload = labels.read("source/"+row["label_source"]); expected = row["label_sha256"]
            else:
                ref = reference["files"][row["id"]]; expected = ref["sha256"]
                payload = (work/"current/inputs/reference-files"/current.R73/ref["path"]).read_bytes()
            need(digest(payload) == expected, "Label content differs")
            entry = {**row, "split": split, "image": f"images/{split}/{row['id']}.png", "label": f"labels/{split}/{row['id']}.txt", "label_sha256": expected}
            frozen(work/"dataset"/entry["label"],payload); entries.append(entry)
    def stage(row):
        path = current.obtain(f"https://media.githubusercontent.com/media/Siuuuers/dl/{current.ASSET_COMMIT}/{row['image_source']}", cache/row["image_source"],row["image_sha256"])
        frozen(work/"dataset"/row["image"],path.read_bytes())
    with ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(stage,entries))
    plan = {"source": source, "protocol": protocol(), "entries": entries, "recipes": {n: p["recipe_settings"] for n,p in plans.items()}}
    frozen_json(work/"plan.json",plan); frozen_json(work/"source.json",source)
    verify_inputs(work,source)
    frozen_json(work/"preflight.json", {**proof, "checkpoints":4,"photographs_each":157,"full_run_status":"prepared_not_executed","planned_image_forwards":628})
    print("Prepared four checkpoints and exact137 training+20 development photographs. No image forwards.",flush=True)


def verify_inputs(work,source):
    plan = read(work/"plan.json"); need(plan["source"] == source and plan["protocol"] == protocol(), "Prepared source/protocol differs")
    totals = defaultdict(Counter)
    for row in plan["entries"]:
        checked(work/"dataset"/row["image"],row["image_sha256"])
        labels = checked(work/"dataset"/row["label"],row["label_sha256"])
        gold = observe.nominal_targets(labels.read_text(),row["id"])
        totals[row["split"]].update(images=1,fronts=len(gold),empty=int(not gold))
    need(dict(totals["training"]) == {"images":137,"fronts":3784,"empty":13} and dict(totals["development"]) == {"images":20,"fronts":658,"empty":3}, "Prepared split scope differs")
    for key, expected in protocol()["checkpoints"].items(): checked(work/"current/models"/(key+".pt"),expected)
    return plan


def collect(work,source):
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    plan = verify_inputs(work,source); preflight()
    need(not any(work.glob("assignment-*.npz")), "Partial raw run preserved; choose a fresh run directory")
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    frozen_selectors = read(ROOT/EVIDENCE/"selectors.json"); lookup=defaultdict(list)
    for row in frozen_selectors["selections"]: lookup[row["checkpoint"],row["image_id"]].append(row)
    all_images, all_cases, calls, states, raw_files = [], [], [], {}, {}
    for key in KEYS:
        model = YOLO(str(work/"current/models"/(key+".pt"))).model.float().to("cpu").eval()
        for parameter in model.parameters(): parameter.requires_grad_(False)
        model.args = get_cfg(overrides={**plan["recipes"][key[:3]],"task":"pose","mode":"train"})
        need(type(model.model[-1]).__name__ == "Pose26" and model.model[-1].reg_max == 1
             and list(model.model[-1].kpt_shape) == [2, 3] and all(not m.training for m in model.modules()), "Expected frozen unfused two-corner Pose26 with reg_max=1")
        before=native.state_hash(model); criterion=model.init_criterion(); actual=[]
        need(type(criterion).__name__ == "E2ELoss" and all(type(getattr(criterion,b)).__name__ == "PoseLoss26" for b in BRANCHES), "Native dual-head criterion differs")
        def forward_hook(module,args):
            need(torch.get_num_threads()==2,"CPU thread count differs before forward")
            actual.append(list(args[0].shape))
        handle=model.register_forward_pre_hook(forward_hook)
        arrays={}; started=time.perf_counter()
        with torch.inference_mode():
            for entry in plan["entries"]:
                batch=native.input_batch(work,entry,"cpu"); input_hash=digest(batch["img"].numpy().tobytes())
                need(list(batch["img"].shape)==[1,3,736,1280],"Input geometry differs")
                if entry["split"]=="development": need(input_hash==frozen_selectors["input_tensor_sha256"][key][entry["id"]],"R82 input tensor differs")
                output=model(batch["img"]); calls.append([key,entry["split"],entry["id"]])
                need(isinstance(output,tuple) and set(output[1])==set(BRANCHES),"Shared unfused output lacks both branches")
                nominal=observe.nominal_targets((work/"dataset"/entry["label"]).read_text(),entry["id"])
                for branch in BRANCHES:
                    observed=observe.observe(getattr(criterion,branch),output[1][branch],batch)
                    if nominal:
                        nominal_boxes=torch.tensor([r["bbox_xyxy_input_px"] for r in nominal],dtype=torch.float64)
                        need(float((observed["boxes"].double()-nominal_boxes).abs().max())<=.001, "Nominal reference and native transformed target geometry differ")
                    row=observe.image_record(observed,entry["split"],entry["id"],branch,getattr(criterion,branch),input_hash)
                    need(row["native_class_gain"]==.5,"Native classification gain differs")
                    all_images.append({"checkpoint":key,**row})
                    selected=lookup[key,entry["id"]] if branch=="one2many" and entry["split"]=="development" else []
                    for fixed in selected:
                        selection=dict(fixed)
                        if selection["descriptive_reference_id"] is None and nominal:
                            box=selection["saved_prediction"]["bbox_xyxy"]
                            ref=max(nominal,key=lambda t:(observe.box_iou(box,t["bbox_xyxy_original_px"]),-t["source_row"]))
                            if observe.box_iou(box,ref["bbox_xyxy_original_px"])>0:
                                selection["descriptive_reference_id"]=ref["target_id"]
                                selection["saved_reference_iou"]=observe.box_iou(box,ref["bbox_xyxy_original_px"])
                        case=observe.case_record(observed,selection,entry["split"],entry["id"],nominal)
                        case["fused_unfused_continuity"]=case_continuity(case)
                        all_cases.append(case)
                    prefix=f"{entry['split']}/{entry['id']}/{branch}/"
                    arrays.update({prefix+k:v for k,v in observe.primitives(observed,[r["anchor_index"] for r in selected]).items()})
                if len(actual)%20==0: print(key,len(actual),"/157 frozen forwards",flush=True)
        handle.remove()
        after=native.state_hash(model)
        need(before==after and all(not m.training for m in model.modules()) and all(p.grad is None and not p.requires_grad for p in model.parameters()),"Frozen model state changed")
        need(actual==[[1,3,736,1280]]*157,"Actual forward-hook scope differs")
        filename="assignment-"+key+".npz"; path=work/filename
        need(not path.exists(),"Existing raw output preserved; use a fresh work directory")
        np.savez_compressed(path,**arrays)
        raw_files[key]={"filename":filename,"sha256":sha(path),"bytes":path.stat().st_size,"branch_images":314}
        states[key]={"before_sha256":before,"after_sha256":after,"actual_image_forwards":len(actual),"warmup_forwards":0,"model_parameter_gradients":False,"seconds":time.perf_counter()-started}
        del model,criterion,arrays
    need(len(calls)==628 and len(all_images)==1256,"Full run scope differs")
    for name,value in (("images.json",all_images),("cases.json.gz",all_cases),("calls.json",calls),("states.json",states),("raw-files.json",raw_files)):
        frozen_json(work/name,value)
    return analyze(work,source)


def analyze(work,source):
    """Replay all objectives and strata solely from saved current raw values."""
    import torch
    import torch.nn.functional as functional
    torch.set_num_threads(2)
    observations=read(work/"images.json"); cases=read(work/"cases.json.gz"); manifest=read(work/"raw-files.json")
    plan=verify_inputs(work,source)
    expected_calls=[[key,row["split"],row["id"]] for key in KEYS for row in plan["entries"]]
    need(read(work/"calls.json")==expected_calls, "Recorded checkpoint/image order differs")
    expected_observations=[tuple(call+[branch]) for call in expected_calls for branch in BRANCHES]
    need([tuple(r[k] for k in ("checkpoint","split","image_id","branch")) for r in observations]==expected_observations,
         "Cached branch-image membership/order differs")
    selector_fields=("checkpoint","image_id","case_kind","case_id","anchor_role","anchor_index")
    selectors=read(ROOT/EVIDENCE/"selectors.json")["selections"]
    need(Counter(tuple(r[k] for k in selector_fields) for r in cases)==Counter(tuple(r[k] for k in selector_fields) for r in selectors),
         "Fixed development case roles differ")
    image_rows=[]; target_rows=[]; groups=defaultdict(list); samples=[]; audit=Counter(); by_image={}
    for key in KEYS:
        path=checked(work/manifest[key]["filename"],manifest[key]["sha256"])
        with np.load(path,allow_pickle=False) as data:
            for obs in (r for r in observations if r["checkpoint"]==key):
                prefix=f"{obs['split']}/{obs['image_id']}/{obs['branch']}/"; ids=data[prefix+"anchor_indices"]
                z32=data[prefix+"all_class_logits"];q32=np.zeros_like(z32);q32[ids]=data[prefix+"q"]
                need(z32.dtype==np.float32 and data[prefix+"q"].dtype==np.float32 and len(ids)==len(np.unique(ids))
                     and np.issubdtype(ids.dtype,np.integer) and np.all((ids>=0)&(ids<len(z32))), "Cached primitive types/anchor IDs differ")
                z=z32.astype(np.float64);q=q32.astype(np.float64)
                fg=np.zeros(len(z),dtype=bool);fg[ids]=data[prefix+"foreground"]
                owners=np.full(len(z),-1,dtype=int);owners[ids[fg[ids]]]=data[prefix+"owner_indices"][fg[ids]]
                gt_known=(data[prefix+"gt_points"][...,2]>0).sum(-1); known=np.full(len(z),-1,dtype=int);known[fg]=gt_known[owners[fg]]
                need(len(z)==19320 and int(fg.sum())==obs["native_foreground"] and np.isfinite(z).all() and np.isfinite(q).all() and ((q>=0)&(q<=1)).all(),"Cached logits/targets/foreground differ")
                native_denominator=float(torch.from_numpy(q32).sum().clamp(min=1))
                native_bce=float(functional.binary_cross_entropy_with_logits(torch.from_numpy(z32),torch.from_numpy(q32),reduction="none").sum())
                need(native_denominator==obs["normalizer"] and native_bce==obs["class_BCE_sum"],"Exact native FP32 BCE/denominator replay differs")
                need(np.array_equal(torch.from_numpy(z32).sigmoid().numpy()[ids],data[prefix+"p"]), "Exact native probability/logit replay differs")
                p,loss,grad=gradients.terms(z,q);scale=obs["native_class_gain"]/obs["normalizer"]
                audit.update(anchors=len(z),foreground=int(fg.sum()),positive_q=int((q>0).sum()),foreground_zero_q=int((fg&(q==0)).sum()),unassigned_positive_q=int((~fg&(q>0)).sum()))
                need(np.isclose(loss["native_bce"].sum(),obs["class_BCE_sum"],rtol=1e-4,atol=.002),"FP64 native BCE replay exceeds recorded numeric bound")
                direction={"all":np.ones(len(z),dtype=bool),"below_target_p_lt_q":p<q,"equal_target_p_eq_q":p==q,"above_target_p_gt_q":p>q}
                identity={k:obs[k] for k in ("checkpoint","split","image_id","branch")}
                for stratum,mask in gradients.masks(fg,q,known).items():
                    for dname,dmask in direction.items():
                        chosen=mask&dmask
                        row={**identity,"stratum":stratum,"direction":dname,"normalizer":obs["normalizer"],"p":gradients.stats(p[chosen]),"q":gradients.stats(q[chosen]),
                             "objectives":{name:gradients.metric(loss[name],grad[name],chosen,scale) for name in gradients.OBJECTIVES}}
                        image_rows.append(row);groups[key,obs["split"],obs["branch"],stratum,dname].append(row)
                for gi,k in enumerate(gt_known):
                    mask=fg&(owners==gi)
                    target_rows.append({**identity,"target_id":f"{obs['image_id']}/R{gi+1:03d}","known_corners":int(k),"assigned_anchors":np.flatnonzero(mask).tolist(),"p":gradients.stats(p[mask]),"q":gradients.stats(q[mask]),
                                        "directions":{dn:{n:gradients.metric(loss[n],grad[n],mask&dm,scale) for n in gradients.OBJECTIVES} for dn,dm in direction.items()}})
                if obs["split"]=="development" and obs["branch"]=="one2many":
                    by_image[key,obs["image_id"],obs["branch"]]=(z,q,p,loss,grad,scale,fg,owners)
                samples.extend((float(z[i]),float(q[i])) for i in np.linspace(0,len(z)-1,17,dtype=int))
    for case in cases:
        z,q,p,loss,grad,scale,fg,owners=by_image[case["checkpoint"],case["image_id"],"one2many"];index=case["anchor_index"]
        expected_owner=f"{case['image_id']}/R{owners[index]+1:03d}" if fg[index] else None
        need(z[index]==case["logit"] and q[index]==case["q"] and bool(fg[index])==case["foreground"]
             and expected_owner==case["owner_target_id"],"Fixed case native logit/target/ownership differs")
        need(case["fused_unfused_continuity"]==case_continuity(case),"Clipped case continuity replay differs")
        samples.append((float(z[index]),float(q[index])))
        mask=np.zeros(len(z),dtype=bool);mask[index]=True
        case["objectives"]={n:gradients.metric(loss[n],grad[n],mask,scale) for n in gradients.OBJECTIVES}
    need(len(observations)==1256 and len(target_rows)==35536 and len(read(work/"calls.json"))==628,"Recorded full scope differs")
    validation=gradients.verify_autograd(samples)
    validation.update(native_fp32_BCE_and_denominator_exact=True, native_probability_logit_exact=True,
                      fixed_case_ownership_and_clipped_continuity_exact=True, exact_branch_image_records=len(observations))
    totals=[]
    for key,rows in sorted(groups.items()):
        values={n:{f:sum(r["objectives"][n][f] for r in rows) for f in rows[0]["objectives"][n]} for n in gradients.OBJECTIVES}
        totals.append(dict(zip(("checkpoint","split","branch","stratum","direction"),key),images=len(rows),objectives=values))
    summary={"schema":"classification-gradients-r84-v1","status":"completed","source":source,"protocol":protocol(),"image_forwards":628,"optimizer_updates":0,"model_parameter_backwards":0,
             "branch_images":1256,"targets":35536,"cases":len(cases),"foreground_q_audit":dict(audit),"groups":totals,"raw_files":manifest,"interpretation":protocol()["interpretation"]}
    for name,value in (("summary.json",summary),("image-strata.json.gz",image_rows),("target-gradients.json.gz",target_rows),("case-gradients.json.gz",cases),("autograd-validation.json",validation)):
        frozen_json(work/name,value)
    print("Replayed all fixed objectives from cached current logits; no trained improvement claimed.",flush=True)
    return summary


def package(work,source):
    summary=analyze(work,source)
    states=read(work/"states.json")
    need(set(states)==set(KEYS) and all(r["before_sha256"]==r["after_sha256"] and r["actual_image_forwards"]==157 and r["warmup_forwards"]==0 and not r["model_parameter_gradients"] for r in states.values()),"Frozen state proof differs")
    names=("plan.json","source.json","preflight.json","images.json","cases.json.gz","calls.json","states.json","raw-files.json","summary.json","image-strata.json.gz","target-gradients.json.gz","case-gradients.json.gz","autograd-validation.json")
    files={n:(work/n).read_bytes() for n in names}
    files["protocol.json"]=encoded(protocol());files["selectors.json"]=(ROOT/EVIDENCE/"selectors.json").read_bytes()
    files.update({"source/"+n:(ROOT/n).read_bytes() for n in source["files_sha256"]})
    files["inventory.json"]=encoded({n:{"bytes":len(v),"sha256":digest(v)} for n,v in files.items()})
    target=work/(PREFIX+"-results.zip")
    if not target.exists():write_zip(target,files)
    with ZipFile(target) as archive:
        need(archive.testzip() is None and set(archive.namelist())==set(files),"Result archive membership differs")
        need(all(archive.read(n)==v for n,v in files.items()),"Result archive bytes differ")
    frozen_json(work/"verification.json",{"status":"passed","archive_sha256":sha(target),"raw_files":summary["raw_files"],"new_image_forwards_in_replay":0,"recorded_image_forwards":628,"source":source})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("freeze-protocol","preflight","prepare","run","verify"))
    p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--work",type=Path);p.add_argument("--cache-dir",type=Path);p.add_argument("--source-commit");p.add_argument("--script-sha256")
    args=p.parse_args()
    if args.action=="freeze-protocol":return freeze_protocol()
    if args.action=="preflight":print(json.dumps(preflight(),indent=2));return
    root,work,cache=(x.resolve() for x in (args.root,args.work,args.cache_dir))
    need(all(not a.is_relative_to(b) and not b.is_relative_to(a) for a,b in ((root,work),(root,cache),(work,cache))),"Keep source/work/cache separate")
    source=source_identity(root,args.source_commit,args.script_sha256)
    if args.action=="prepare":return prepare(work,cache,source)
    verify_inputs(work,source)
    if args.action=="run":
        need(not (work/"summary.json").exists(),"Completed output preserved; use verify or fresh work directory")
        collect(work,source)
    else:package(work,source)


if __name__=="__main__":main()

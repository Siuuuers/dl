#!/usr/bin/env python3
"""Frozen PR158 assignment and box-gradient snapshot on exact existing images."""
import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import urllib.request
from zipfile import ZipFile, ZIP_DEFLATED

sys.dont_write_bytecode = True
import audit_score_assignment_r65 as previous
import current_assignment_measurements_r74 as measures
from compare_box_gradients_r74 import protocol as gradient_protocol, run_gradient_audit

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL_PATH="docs/thesis/evidence/current-assignment-r74/protocol.json"
PARTIAL="docs/thesis/evidence/partial-front-r74"
R69="docs/thesis/evidence/current-proposals-r69"
R73="data/reviews/fronts-2026-11-29-r73"
RETURN_COMMIT="6bde3b7a759604d605965d468e6102bf99bf7946"
RETURN_PATH="results/l4/baomai-training-label-comparison-r61-l4-001/"
IMAGE_COMMIT="ea4ac955f2dfaf1add24c243599715f802eb41a7"
MODEL_SHA="c749fcff2126467cbc770f75a71fd79da51ebd08308ba909a448c3dd8cb5b372"
MODEL_BYTES=21704814
MODEL_NAME="reviewed_labels-last.pt"
ARCHIVE_NAME="training-labels-pr158.zip"
ARCHIVE_SHA="33dbf73b0d8e145fb0aa74184b16a306d148f0b177787349b13465e7b77c3974"
PLAN_SHA="2eb13bd2cb4b7741ea6825da58158f1f43bd0ca6660098b2de1707434146d642"
MANIFEST_SHA="fdba6b57af71eac70484a08dfb7654dd3823261e2165cbd1c8b54a1f7fc59204"
REFERENCE_SHA="34eac516fb6a989f143eca55db7bce9521d64cffe83d5d5da045f801dadede4c"
RAW_SHA="c26ccba90d28a6dab9c2f6bd1049b19374d0ddbf60594377ab9e81332454e2b6"
JOIN_SHA="9340405302363c550e0cb42ebbe2c8d02edd347b4285fb18854328fe29f6745b"
RESULT_NAME="baomai-current-assignment-r74-results.zip"
need=previous.need


def encoded(value):
    return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    need(not path.exists() or path.read_bytes()==data,"Different existing file preserved: "+str(path))
    path.write_bytes(data)


def read(path):
    data=Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def checked(path,expected):
    need(Path(path).is_file() and sha(path)==expected,"Input identity differs: "+str(path))
    return Path(path)


def protocol():
    return {"schema":"current-assignment-r74-protocol-v1","checkpoint_sha256":MODEL_SHA,
            "training":False,"optimizer_updates":0,"annotation_edits":False,
            "source_scope":"unaugmented training/development photographs at inference letterbox geometry",
            "splits":{"training":{"photos":137,"fronts":3784,"known_corner_strata":[137,457,3190]},
                      "development":{"photos":20,"fronts":658,"reference":"r73","known_corner_strata":[18,57,583]}},
            "image_forwards":157,"warmup_image_forwards":0,"batch_size":1,
            "model_mode":"eval, unfused, FP32, CPU, all parameters require_grad=False",
            "input":"native LetterBox(new_shape=(1280,1280),auto=True,stride=32,scaleup=False), RGB CHW /255",
            "input_shape":[1,3,736,1280],"random_augmentation":False,
            "heads":{"primary":"one2many: current ordinary-NMS inference head","secondary":"one2one: diagnostic only"},
            "native_assignment":"unchanged PoseTaskAlignedAssigner with exact native inputs and returned output guards on all314 branch-images",
            "quality":"clamped CIoU when no corner is known, mean(clamped CIoU, known-only OKS) otherwise",
            "normalization":"native per-target alignment normalization after conflict and topk2 selection, independently reconstructed exactly",
            "score_proxy":"cls_gain*(sigmoid(logit)-detached_q)/max(sum(q),1), conditional BCE logit derivative only",
            "native_class_gain":0.5,"E2E_combination_weights_applied":False,
            "snapshot_not_historical_training":True,"recognition_accuracy_measurement":False,
            "case_selection":"fixed R73 original-view18miss selectors and50unmatched original anchor IDs from independent saved-pool audit",
            "case_owner":"actual native foreground owner and q retained, descriptive reference is separate and may be null",
            "raw_cache":"all eligible/foreground/case anchors with exact primitives and full19320 class logits per branch",
            "border_contact":"nominal reference edge within1e-4pixel of corresponding image border",
            "target_score_summaries":"assigned per-target max/mean p and q, grouped separately from anchor-weighted summaries",
            "geometry_guards":"all157 source images1280x720, native tensor736x1280, nominal +8pixel vertical padding agrees with native transformed GT within0.001pixel",
            "development_continuity":"input tensor hash must equal R69; report all continuous fused/unfused output differences without equivalence assumption",
            "comparison_thresholds":{"saved_box_matching_iou":0.5,"saved_score_strictly_above":0.25},
            "native_sources_sha256":previous.NATIVE_FILES,
            "source_archives":{"PR158":ARCHIVE_SHA,"PR158_plan":PLAN_SHA,"return_manifest":MANIFEST_SHA,
                               "r73_manifest":REFERENCE_SHA,"R69_decoded":RAW_SHA,"development_join":JOIN_SHA},
            "box_gradient_comparison":gradient_protocol()}


def source_files(root):
    pending={Path(__file__).name,"current_assignment_measurements_r74.py","compare_box_gradients_r74.py",
             "build_current_assignment_r74_notebook.py"};seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        path=root/"scripts"/name
        need(path.is_file() and not path.is_symlink(),"Missing source: "+name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules=[v.name for v in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for module in modules:
                candidate=module.split(".")[0]+".py"
                if (root/"scripts"/candidate).is_file() and candidate not in seen:pending.add(candidate)
    return {"scripts/"+name:sha(root/"scripts"/name) for name in sorted(seen)}


def source_check(root,commit,driver_sha):
    need(root==ROOT and re.fullmatch("[0-9a-f]{40}",commit or "") and re.fullmatch("[0-9a-f]{64}",driver_sha or ""),"Complete published source identities required")
    need(subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()==commit,"Wrong source commit")
    need(not subprocess.check_output(["git","status","--porcelain","--untracked-files=all"],cwd=root,text=True).strip(),"Changed source preserved, use a clean pinned checkout")
    checked(Path(__file__),driver_sha)
    need(read(root/PROTOCOL_PATH)==protocol(),"Published fixed protocol differs from implementation")
    files=source_files(root)
    for path in [PROTOCOL_PATH,R73+"/manifest.json",PARTIAL+"/development-join-cases.json",PARTIAL+"/targets.json.gz",PARTIAL+"/misses.json.gz",R69+"/traces.json.gz",R69+"/repository-storage.json"]:
        files[path]=sha(root/path)
    for path in sorted((root/R73/"labels").glob("*.txt")):files[str(path.relative_to(root))]=sha(path)
    return {"commit":commit,"driver_sha256":driver_sha,"files_sha256":files,"clean_checkout":True}


def obtain(url,path,expected,allow_download):
    if not path.exists():
        need(allow_download,"Missing cached input: "+str(path))
        with urllib.request.urlopen(url,timeout=60) as response:data=response.read()
        need(hashlib.sha256(data).hexdigest()==expected,"Downloaded bytes differ: "+path.name)
        frozen(path,data)
    return checked(path,expected)


def prepare(root,work,inputs,source,allow_download):
    prefix=f"https://raw.githubusercontent.com/Siuuuers/dl/{RETURN_COMMIT}/{RETURN_PATH}"
    obtain(prefix+"baomai-training-label-comparison-r61-results.zip",inputs/ARCHIVE_NAME,ARCHIVE_SHA,allow_download)
    manifest_path=obtain(prefix+"return-manifest.json",inputs/"pr158-return-manifest.json",MANIFEST_SHA,allow_download)
    spec=read(manifest_path)["models"]["reviewed_labels"]
    need(spec["model_sha256"]==MODEL_SHA and spec["model_bytes"]==MODEL_BYTES and spec["model_file"]==MODEL_NAME,"Model inventory differs")
    if not (inputs/MODEL_NAME).exists():
        parts=[]
        for part in spec["parts"]:
            wrapper=obtain(prefix+part["file"],inputs/part["file"],part["sha256"],allow_download)
            with ZipFile(wrapper) as archive:
                need(archive.namelist()==[part["member"]] and archive.testzip() is None,"Model wrapper differs")
                payload=archive.read(part["member"])
            need(len(payload)==part["member_bytes"] and hashlib.sha256(payload).hexdigest()==part["member_sha256"],"Model slice differs")
            parts.append(payload)
        frozen(inputs/MODEL_NAME,b"".join(parts))
    checked(inputs/MODEL_NAME,MODEL_SHA)
    need((inputs/MODEL_NAME).stat().st_size==MODEL_BYTES,"Model byte count differs")
    with ZipFile(inputs/ARCHIVE_NAME) as archive:
        plan_bytes=archive.read("plan.json")
        need(hashlib.sha256(plan_bytes).hexdigest()==PLAN_SHA,"PR158 plan differs")
        prior=json.loads(plan_bytes)
        original=prior["roles"]["reviewed_labels"]
        training=sorted((r for r in original if r["split"]=="train"),key=lambda r:r["id"])
        development=sorted((r for r in original if r["split"]=="val"),key=lambda r:r["id"])
        need(len(training)==137 and len(development)==20,"PR158 photograph inventory differs")
        label_bytes={r["id"]:archive.read("source/"+r["label_source"]) for r in training}
    reference=read(checked(root/R73/"manifest.json",REFERENCE_SHA))
    entries=[]
    for split,rows in (("training",training),("development",development)):
        for row in rows:
            expected=row["label_sha256"] if split=="training" else reference["files"][row["id"]]["sha256"]
            payload=label_bytes[row["id"]] if split=="training" else checked(root/R73/reference["files"][row["id"]]["path"],expected).read_bytes()
            need(hashlib.sha256(payload).hexdigest()==expected,"Source label differs")
            entry={"id":row["id"],"split":split,"image":f"images/{split}/{row['id']}.png","image_source":row["image_source"],
                   "image_sha256":row["image_sha256"],"label":f"labels/{split}/{row['id']}.txt","label_sha256":expected,
                   "label_source":row["label_source"] if split=="training" else R73+"/"+reference["files"][row["id"]]["path"]}
            entries.append(entry);frozen(work/"dataset"/entry["label"],payload)
    def stage_image(row):
        path=obtain(f"https://media.githubusercontent.com/media/Siuuuers/dl/{IMAGE_COMMIT}/{row['image_source']}",inputs/"images"/(row["id"]+".png"),row["image_sha256"],allow_download)
        need(previous.r61.image_size(path.read_bytes())==(1280,720),"Source image geometry differs")
        frozen(work/"dataset"/row["image"],path.read_bytes())
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(stage_image,entries))
    frozen(work/"models"/MODEL_NAME,(inputs/MODEL_NAME).read_bytes())
    storage=read(root/R69/"repository-storage.json")
    raw_path=inputs/"decoded-proposals-r69.npz"
    if not raw_path.exists():
        archive_bytes=b"".join(checked(root/part["repository_path"],part["sha256"]).read_bytes() for part in storage["parts"])
        need(hashlib.sha256(archive_bytes).hexdigest()==storage["original_archive"]["sha256"],"R69 concatenated archive differs")
        with ZipFile(io.BytesIO(archive_bytes)) as archive:frozen(raw_path,archive.read("decoded-proposals.npz"))
    checked(raw_path,RAW_SHA)
    frozen(work/"inputs/decoded-proposals-r69.npz",raw_path.read_bytes())
    checked(root/PARTIAL/"development-join-cases.json",JOIN_SHA)
    plan={"schema":"current-assignment-r74-plan-v1","source":source,"protocol":protocol(),"entries":entries,
          "recipe_settings":prior["recipe_settings"],"recipe":prior["recipe"],
          "PR158_plan_sha256":PLAN_SHA,"PR158_archive_sha256":ARCHIVE_SHA,"model_sha256":MODEL_SHA,
          "development_reference_manifest_sha256":REFERENCE_SHA}
    frozen(work/"plan.json",encoded(plan));verify_stage(root,work,source)
    print("Prepared 137 training and 20 development photographs. No checkpoint inference has run.",flush=True)


def verify_stage(root,work,source):
    plan=read(work/"plan.json")
    need(plan["source"]==source and plan["protocol"]==protocol(),"Source/protocol binding differs")
    counts=defaultdict(Counter)
    for row in plan["entries"]:
        checked(work/"dataset"/row["image"],row["image_sha256"])
        label=checked(work/"dataset"/row["label"],row["label_sha256"])
        targets=measures.nominal_targets(label.read_text(),row["id"])
        counts[row["split"]].update({"photos":1,"fronts":len(targets),"empty":int(not targets)})
        counts[row["split"]].update(str(r["known_corners"]) for r in targets)
    need(dict(counts["training"])=={"photos":137,"fronts":3784,"empty":13,"0":137,"1":457,"2":3190},"Training inventory differs")
    need(dict(counts["development"])=={"photos":20,"fronts":658,"empty":3,"0":18,"1":57,"2":583},"Development inventory differs")
    checked(work/"models"/MODEL_NAME,MODEL_SHA);checked(work/"inputs/decoded-proposals-r69.npz",RAW_SHA)
    return plan


def fixed_cases(root):
    selected=defaultdict(list);unavailable=[]
    for row in read(root/PARTIAL/"development-join-cases.json")["rows"]:
        selected[row["image"]].append({"case_kind":"unmatched","case_id":row["final_prediction_id"],"anchor_role":"retained_output",
              "anchor_index":row["native_original_anchor_index"],"descriptive_reference_id":row["descriptive_reference_id"],
              "saved_status":row["status"],"saved_candidate_id":row["native_candidate_id"],"saved_prediction":row["native_prediction"]})
    misses=read(root/PARTIAL/"misses.json.gz")
    need(len(misses)==18,"Fixed miss inventory differs")
    for row in misses:
        for role,key in (("best_iou","best_iou_candidate"),("highest_eligible_score","highest_score_eligible_candidate")):
            candidate=row["views"]["original"][key]
            common={"case_kind":"miss","case_id":row["reference_id"],"anchor_role":role,"descriptive_reference_id":row["reference_id"],
                    "saved_status":row["views"]["original"]["stage"]}
            if candidate is None:
                unavailable.append({"image_id":row["image"],**common,"anchor_index":None,"reason":"No saved decoded box reaches IoU0.50"})
            else:
                selected[row["image"]].append({**common,"anchor_index":candidate["anchor_index"],"saved_candidate_id":candidate["candidate_id"],
                                               "saved_prediction":candidate["prediction"]})
    need(sum(r["case_kind"]=="unmatched" for rows in selected.values() for r in rows)==50,"Unmatched case inventory differs")
    return selected,unavailable


def audit(root,work,source):
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    plan=verify_stage(root,work,source)
    folder=work/"results";need(not folder.exists(),"Existing results preserved, choose a fresh work folder")
    runtime=previous.native_contract()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(46)
    runtime["R74_observer_synthetic_preflight"]=measures.synthetic_preflight()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    runtime.update(device="cpu",requested_cpu_threads=2,requested_cpu_interop_threads=1,cpu_threads=torch.get_num_threads(),
                   cpu_interop_threads=torch.get_num_interop_threads(),platform=platform.platform(),
                   deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),started_unix=time.time())
    model=YOLO(str(work/"models"/MODEL_NAME)).model.float().to("cpu").eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    model.args=get_cfg(overrides={**plan["recipe_settings"],"task":"pose","mode":"train"})
    need(type(model.model[-1]).__name__=="Pose26" and all(not module.training for module in model.modules()),"Expected frozen unfused Pose26")
    before=previous.state_hash(model);criterion=model.init_criterion()
    need(type(criterion).__name__=="E2ELoss","Expected native two-head pose criterion")
    baseline={r["reference_id"]:{"saved_final_matched":r["matched_final_prediction_index"] is not None,
              "saved_original_stage":r["views"]["original"]["stage"]} for r in read(root/PARTIAL/"targets.json.gz")}
    selections,unavailable=fixed_cases(root)
    traces=read(root/R69/"traces.json.gz")["original"]
    saved=np.load(work/"inputs/decoded-proposals-r69.npz",allow_pickle=False)
    target_rows=[];image_rows=[];assigned=[];cases=[];training_boxes=[];continuous=[];arrays={}
    counts=Counter();forward_seconds=0.0;start=time.perf_counter()
    with torch.inference_mode():
        for index,entry in enumerate(plan["entries"]):
            nominal=measures.nominal_targets((work/"dataset"/entry["label"]).read_text(),entry["id"])
            if entry["split"]=="training":training_boxes.extend({k:r[k] for k in ("image_id","target_id","bbox_xyxy_input_px")} for r in nominal)
            batch=previous.input_batch(work,entry,"cpu")
            need(list(batch["img"].shape)==[1,3,736,1280],"Fixed inference tensor geometry differs")
            input_hash=hashlib.sha256(batch["img"].contiguous().numpy().tobytes()).hexdigest()
            tick=time.perf_counter();outputs=model(batch["img"]);forward_seconds+=time.perf_counter()-tick
            counts[entry["split"]]+=1
            need(isinstance(outputs,tuple) and set(outputs[1])=={"one2many","one2one"},"Native head inventory differs")
            for branch_name in ("one2many","one2one"):
                branch=getattr(criterion,branch_name)
                need(type(branch).__name__=="PoseLoss26","Unexpected native branch criterion")
                data=measures.observe(branch,outputs[1][branch_name],batch)
                if nominal:
                    nominal_boxes=torch.tensor([r["bbox_xyxy_input_px"] for r in nominal],dtype=torch.float64)
                    need(float((data["boxes"].double()-nominal_boxes).abs().max())<=.001,"Nominal +8pixel reference geometry differs from native transform")
                target_rows.extend(measures.target_records(data,entry["split"],entry["id"],branch_name,nominal,baseline))
                image_rows.append(measures.image_record(data,entry["split"],entry["id"],branch_name,branch,input_hash))
                selected=selections.get(entry["id"],[]) if entry["split"]=="development" and branch_name=="one2many" else []
                prefix=f"{entry['split']}/{entry['id']}/{branch_name}/"
                arrays.update({prefix+key:value for key,value in measures.primitives(data,[r["anchor_index"] for r in selected]).items()})
                if branch_name=="one2many":
                    assigned.extend(measures.anchor_record(data,int(a),entry["split"],entry["id"],nominal) for a in data["fg"].nonzero().flatten())
                    cases.extend(measures.case_record(data,r,entry["split"],entry["id"],nominal) for r in selected)
                    if entry["split"]=="development":
                        continuous.append(measures.continuity(data,saved["original/"+entry["id"]],input_hash,traces[entry["id"]],entry["id"]))
            if (index+1)%10==0 or index+1==157:print(f"Frozen photographs {index+1}/157, {time.perf_counter()-start:.1f}s elapsed",flush=True)
        after=previous.state_hash(model)
        need(before==after and all(not m.training for m in model.modules()) and all(p.grad is None for p in model.parameters()),"Model state or gradients changed")
    need(dict(counts)=={"training":137,"development":20} and len(target_rows)==8884 and len(image_rows)==314,"Completed scope differs")
    need(len(training_boxes)==3784 and len(continuous)==20 and sum(r["case_kind"]=="unmatched" for r in cases)==50,"Diagnostic evidence inventory differs")
    runtime.update(finished_unix=time.time(),frozen_pass_seconds=time.perf_counter()-start,image_forward_seconds=forward_seconds,
                   cpu_threads_after=torch.get_num_threads(),cpu_interop_threads_after=torch.get_num_interop_threads())
    invariants={"parameter_and_buffer_sha256_before":before,"parameter_and_buffer_sha256_after":after,"all_modules_eval":True,
                "all_model_parameter_gradients_none":True,"all_model_parameters_requires_grad_false":True,
                "image_forwards":157,"warmup_image_forwards":0,"native_input_guards":314,"normalized_q_exact_guards":314}
    folder.mkdir(parents=True)
    for name,value in (("targets.json.gz",target_rows),("images.json",image_rows),("assigned-boxes.json.gz",assigned),
                       ("case-anchors.json.gz",cases),("unavailable-case-selectors.json",unavailable),
                       ("training-boxes.json",{"schema":"r74-training-nominal-boxes-v1","rows":training_boxes,"source":source,"PR158_plan_sha256":PLAN_SHA}),
                       ("development-continuity.json",continuous),("runtime.json",runtime),("invariants.json",invariants)):
        payload=encoded(value);frozen(folder/name,gzip.compress(payload,mtime=0) if name.endswith(".gz") else payload)
    np.savez_compressed(folder/"assignment-primitives.npz",**arrays)
    # Model inference context has ended. This differentiates fresh leaf box tensors only.
    gradient=run_gradient_audit(folder/"assigned-boxes.json.gz",folder/"case-anchors.json.gz",folder/"training-boxes.json",folder/"box-gradients")
    need(previous.state_hash(model)==before and all(p.grad is None for p in model.parameters()),"Leaf diagnostic affected frozen model")
    summary={"schema":"current-assignment-r74-v1","completed":True,"protocol":protocol(),"source":source,
             "plan_sha256":sha(work/"plan.json"),"counts":dict(counts),"fronts":{"training":3784,"development":658},
             "branches":{"one2many":"primary current ordinary-NMS head","one2one":"secondary diagnostic"},
             "target_rows":len(target_rows),"branch_image_rows":len(image_rows),"assigned_one2many_anchors":len(assigned),
             "case_rows":len(cases),"unavailable_case_selectors":len(unavailable),"groups":measures.summary_groups(target_rows),
             "runtime":runtime,"invariants":invariants,"box_gradient_summary":gradient,
             "interpretation":"Frozen, unaugmented label-conditioned snapshot. Development diagnostic is separate from recognition evaluation. No historical-training causal claim or model improvement is measured."}
    frozen(folder/"summary.json",encoded(summary));saved.close()
    print(f"Completed 157 frozen forwards, {len(assigned)} assigned primary-head anchors and {len(cases)} fixed case selectors.",flush=True)


def package(root,work,source):
    verify_stage(root,work,source)
    folder=work/"results";summary=read(folder/"summary.json")
    need(summary["completed"] and summary["source"]==source and summary["invariants"]["image_forwards"]==157,"Incomplete diagnostic")
    need(len(read(folder/"targets.json.gz"))==8884 and len(read(folder/"images.json"))==314,"Result inventory differs")
    entries={"plan.json":(work/"plan.json").read_bytes(),"protocol.json":(root/PROTOCOL_PATH).read_bytes()}
    for path in sorted(folder.rglob("*")):
        if path.is_file():entries[str(path.relative_to(folder))]=path.read_bytes()
    for name,expected in source["files_sha256"].items():entries["source/"+name]=checked(root/name,expected).read_bytes()
    receipt={"schema":"current-assignment-r74-package-v1","source_commit":source["commit"],"completed":True,
             "files":{k:{"bytes":len(v),"sha256":hashlib.sha256(v).hexdigest()} for k,v in sorted(entries.items())}}
    entries["package-validation.json"]=encoded(receipt)
    path=work/RESULT_NAME;need(not path.exists(),"Existing result archive preserved")
    with ZipFile(path,"w",compression=ZIP_DEFLATED,compresslevel=6) as archive:
        for name,payload in sorted(entries.items()):archive.writestr(name,payload)
    with ZipFile(path) as archive:
        need(archive.testzip() is None and set(archive.namelist())==set(entries),"Archive verification failed")
        need(all(archive.read(k)==v for k,v in entries.items()),"Archive bytes differ")
    frozen(work/"archive-receipt.json",encoded({"filename":path.name,"sha256":sha(path),"bytes":path.stat().st_size,
           "source_commit":source["commit"],"members":len(entries),"completed":True}))
    print(json.dumps(read(work/"archive-receipt.json"),indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","audit","package"))
    parser.add_argument("--root",type=Path,default=ROOT);parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--inputs",type=Path,required=True);parser.add_argument("--source-commit",required=True)
    parser.add_argument("--driver-sha",required=True);parser.add_argument("--download",action="store_true")
    args=parser.parse_args();root=args.root.resolve();work=args.work.resolve();inputs=args.inputs.resolve()
    source=source_check(root,args.source_commit,args.driver_sha)
    if args.action=="prepare":prepare(root,work,inputs,source,args.download)
    elif args.action=="audit":audit(root,work,source)
    else:package(root,work,source)


if __name__=="__main__":main()

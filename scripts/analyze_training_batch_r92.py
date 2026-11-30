#!/usr/bin/env python3
"""Four frozen TRAIN-mode graphs for QFL/background-mixture gradient diagnosis.

Native targets, geometry losses and batch normalization are retained. Parameters
are never updated. Temporary buffers, module modes and RNG are restored after
all gradients from a graph have been collected. No inference recipe is selected.
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import gc
import gzip
import hashlib
import importlib.metadata as md
import inspect
import io
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

sys.dont_write_bytecode = True
import numpy as np
import audit_score_assignment_r65 as native
import audit_training_augmentation_r63 as augmentation
import quality_focal_r61 as focal
import run_quality_focal_r61 as original
import package_qfl_assignment_return_r90 as wrapping
from pose_checkpoint import get_recipe, recipe_identity

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "baomai-training-batch-r92"
EVIDENCE = "docs/thesis/evidence/training-batch-r92"
PINNED_PACKAGES = {"ultralytics": "8.4.182", "opencv-python": "5.0.0.93",
                   "numpy": "2.4.6", "Pillow": "13.0.0"}
EXTRA_NATIVE = {
    "models/yolo/detect/train.py": "584e9c89f73f4c4ff68e2870c9e0778d254d808c421746c7ad66163b143b36d6",
    "data/build.py": "16f13c60db87c051aec086eae82263dc7227207a8c2326c0365f013471c2609f",
}
BRANCHES = ("one2many", "one2one")
BATCH_KINDS = ("mixed", "nonempty")
SNAPSHOTS = ("initializer", "qfl_return")
COMPONENTS = tuple(h + "/" + c for h in BRANCHES
                   for c in ("classification_qfl", "background_delta", "box", "pose"))
OBJECTIVES = ("qfl", "both_heads_background_half", "one2one_background_half")
SCORE_BINS = (0., .001, .01, .1, .25, .7023634450182954, 1.)
need, sha, checked, frozen, encoded = native.need, native.sha, native.checked, wrapping.frozen, wrapping.encoded


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def save(path, value):
    raw = encoded(value)
    frozen(Path(path), gzip.compress(raw, mtime=0) if str(path).endswith(".gz") else raw)


def save_npz(path, arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    frozen(Path(path), buffer.getvalue())


def array_sha(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(value.dtype).encode() + str(value.shape).encode() + value.tobytes())
    return h.hexdigest()


def protocol():
    return {
        "schema": "training-batch-r92-protocol-v1", "status": "prepared_not_executed",
        "training_inventory": {"images": 142, "fronts": 3999, "originally_empty": 13,
                               "source": "Original paired QFL training cohort, not later 137-photo pairs"},
        "recipe": recipe_identity(original.RECIPE), "recipe_settings": get_recipe(original.RECIPE),
        "seed": 46, "workers": 0, "batch_size": 4,
        "selection": "Traverse one native training-loader epoch. Select first augmented mixed empty/nonempty batch with a one-known-corner target, and first augmented nonempty-only batch with such a target. Require four images. No seed retry or selection by losses. If a kind is absent, return selection_unavailable with zero model forwards.",
        "snapshots": {"initializer": original.INIT, "qfl_return": native.MODELS["candidate"]},
        "branch_context": {"initializer": {"one2many": .8, "one2one": .2},
                           "qfl_return": {"one2many": .1, "one2one": .9}},
        "planned_model_forwards": 4, "planned_parameter_gradient_calls": 32,
        "planned_logit_gradient_calls": 16, "optimizer_updates": 0,
        "objectives": list(OBJECTIVES), "components": list(COMPONENTS),
        "candidate": "QFL plus half of BCE-minus-QFL only on actual native background. The third objective applies that delta only to one2one. Foreground with q=0 remains foreground.",
        "loss_contract": "Native detached targets, original batch target-score sum clamped once, class gain and native batch-size multiplier, unchanged box/pose/RLE terms and class weights.",
        "input_contract": "Native augmentation and DetectionTrainer.preprocess_batch, then save exact consumed tensors once and reuse for both snapshots. No inference augmentation or reflection averaging.",
        "model_mode": "TRAIN, unfused FP32, native one2one feature detachment. Allow gradients without optimizer, scheduler, EMA or clipping steps.",
        "state": "Snapshot all parameters, registered buffers (including nonpersistent buffers), module modes, requires_grad flags and Python/NumPy/Torch CPU/CUDA RNG. Restore only after all requested gradients from the graph have been collected. Verify exact final parameter/buffer/state hashes.",
        "gradient_storage": "Eight actual component gradients per graph; FP64 per-parameter Gram matrices retain their norms and cross-products. Full-objective norms are linear-combination calculations, not a separate native total backward or an optimizer update.",
        "clipping": "No clipping applied. Prospective clip factors may be calculated from the combined norm only if the installed Torch helper confirms denominator epsilon 1e-6. Native training uses global max norm 10, which can couple update scale even when the one2one delta has no shared-feature route.",
        "limits": "Local augmented-batch derivatives. No trained recognition result, historical gradient reconstruction, calibrated error probability, or guarantee that useful background-assigned detections survive. No new inference default.",
    }


def source_files(root=ROOT):
    pending = {Path(__file__).name, "build_training_batch_r92_notebook.py"}
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = root / "scripts" / name
        need(path.is_file() and not path.is_symlink(), "Missing source dependency: " + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            names = [n.name for n in node.names] if isinstance(node, ast.Import) else \
                    [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for module in names:
                candidate = module.split(".")[0] + ".py"
                if (root / "scripts" / candidate).is_file():
                    pending.add(candidate)
    return {"scripts/" + n: sha(root / "scripts" / n) for n in sorted(seen)}


def source_identity(root, commit, driver_sha):
    need(root == ROOT and re.fullmatch(r"[0-9a-f]{40}", commit or "")
         and re.fullmatch(r"[0-9a-f]{64}", driver_sha or ""), "Complete published source pin required")
    need(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() == commit,
         "Wrong source checkout preserved")
    need(not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"],
                                    cwd=root, text=True).strip(), "Changed source preserved; choose a fresh base")
    checked(Path(__file__), driver_sha)
    files = source_files(root)
    for name, expected in files.items():
        data = subprocess.check_output(["git", "show", commit + ":" + name], cwd=root)
        need(hashlib.sha256(data).hexdigest() == expected, "Source differs from published object: " + name)
    return {"commit": commit, "driver_sha256": driver_sha, "files_sha256": files}


def select_kind(counts, one_corner):
    if len(counts) != 4 or not one_corner:
        return None
    empty = sum(n == 0 for n in counts)
    return "mixed" if 0 < empty < 4 else "nonempty" if empty == 0 else None


def coefficients(weights):
    q = np.array([weights[h] if c != "background_delta" else 0.
                  for h in BRANCHES for c in ("classification_qfl", "background_delta", "box", "pose")])
    both = q.copy()
    both[[1, 5]] = [weights[h] for h in BRANCHES]
    one = q.copy()
    one[5] = weights["one2one"]
    return dict(zip(OBJECTIVES, (q, both, one)))


def norm_dot(gram, a, b):
    aa, bb, ab = float(a @ gram @ a), float(b @ gram @ b), float(a @ gram @ b)
    scale = max(float(np.abs(gram).max()), 1.)
    need(aa >= -1e-10 * scale and bb >= -1e-10 * scale, "Negative Gram norm beyond rounding")
    na, nb = math.sqrt(max(aa, 0.)), math.sqrt(max(bb, 0.))
    return {"left_norm": na, "right_norm": nb, "dot": ab,
            "cosine": ab / (na * nb) if na and nb else None}


def gram_summary(grams, groups, weights, clip_epsilon=None, connected=None):
    result = {}
    coeff = coefficients(weights)
    for group in ("all", *sorted(set(groups))):
        ids = list(range(len(groups))) if group == "all" else [i for i, g in enumerate(groups) if g == group]
        g = grams[ids].sum(0)
        rows = {name: norm_dot(g, coeff["qfl"], values) for name, values in coeff.items()}
        if group == "all":
            for row in rows.values():
                row["prospective_global_clip_factor"] = min(1., 10. / (row["right_norm"] + clip_epsilon)) \
                    if clip_epsilon is not None else None
        cls = np.zeros(8); box = np.zeros(8); pose = np.zeros(8)
        ordered = [weights[h] for h in BRANCHES]
        cls[[0, 4]], box[[2, 6]], pose[[3, 7]] = ordered, ordered, ordered
        result[group] = {"parameters": len(ids), "objectives": rows,
                         "classification_vs_box": norm_dot(g, cls, box),
                         "classification_vs_pose": norm_dot(g, cls, pose),
                         "component_norms": dict(zip(COMPONENTS, np.sqrt(np.maximum(np.diag(g), 0.)).tolist()))}
        if connected is not None:
            flags=connected[ids]
            zero=np.diagonal(grams[ids],axis1=1,axis2=2)==0
            result[group]["connected_parameter_counts"]=dict(zip(COMPONENTS,flags.sum(0).astype(int).tolist()))
            result[group]["connected_zero_gradient_parameter_counts"]=dict(zip(COMPONENTS,(flags&zero).sum(0).astype(int).tolist()))
            result[group]["disconnected_parameter_counts"]=dict(zip(COMPONENTS,(~flags).sum(0).astype(int).tolist()))
    return result


def scalar_check():
    # This standalone check needs NumPy only, not model packages or network.
    z = np.array([-8., -2., -.5, 0., 1., 3., 8.])
    q = np.array([0., .6, 0., .5, .9, 0., 1.])
    fg = np.array([True, True, False, True, True, False, True])
    def objective(values):
        p = 1. / (1. + np.exp(-values))
        b = np.maximum(values, 0) - values * q + np.log1p(np.exp(-np.abs(values)))
        f = (p-q)**2 * b
        return f, f + np.where(fg, 0., .5*(b-f))
    p = 1. / (1. + np.exp(-z))
    b = np.maximum(z, 0) - z*q + np.log1p(np.exp(-np.abs(z)))
    g = (p-q)*((p-q)**2 + 2*p*(1-p)*b)
    gm = np.where(fg, g, .5*(g+p-q))
    step = 1e-5
    errors = [float(np.abs((hi-lo)/(2*step)-exact).max()) for hi,lo,exact in
              zip(objective(z+step),objective(z-step),(g,gm))]
    need(max(errors) < 2e-9 and np.array_equal(g[fg], gm[fg]), "Scalar mixture derivative check failed")
    need(select_kind([0, 2, 3, 1], 1) == "mixed" and select_kind([1, 2, 3, 1], 1) == "nonempty"
         and select_kind([0,0,0,0], 1) is None and select_kind([1,2,3,1], 0) is None
         and select_kind([1, 2], 1) is None, "Batch selection fixture failed")
    rng = np.random.default_rng(46)
    vectors = rng.normal(size=(5,8,11))
    vectors[0:2,4:6] = 0
    grams = np.einsum("pck,pdk->pcd",vectors,vectors)
    weights = {"one2many": .1, "one2one": .9}
    results = gram_summary(grams, ["shared_features"]*2+["head"]*3, weights, 1e-6)
    errors_gram = []
    for name, c in coefficients(weights).items():
        direct = np.linalg.norm(np.einsum("c,pck->pk",c,vectors))
        errors_gram.append(abs(direct-results["all"]["objectives"][name]["right_norm"]))
    need(max(errors_gram)<1e-12, "Gram combination differs from direct gradient vectors")
    need(results["shared_features"]["objectives"]["qfl"]["right_norm"] ==
         results["shared_features"]["objectives"]["one2one_background_half"]["right_norm"],
         "Detached one2one fixture changed shared gradient")
    return {"status":"passed", "scalar_derivative_max_abs_error":max(errors),
            "foreground_zero_q_preserved":True,"selection_cases":5,
            "gram_combination_max_abs_error":max(errors_gram),"model_forwards":0,"optimizer_updates":0}


def configure_runtime(device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from ultralytics.utils.torch_utils import init_seeds
    for name, expected in PINNED_PACKAGES.items():
        need(md.version(name)==expected, "Package version differs: "+name)
    runtime = native.native_contract()
    focal.verify_native_sources()
    augmentation_runtime = augmentation.native_contract()
    import ultralytics
    for name, expected in EXTRA_NATIVE.items():
        checked(Path(ultralytics.__file__).parent/name,expected)
    torch.set_num_threads(2)
    init_seeds(46, deterministic=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if device=="auto" else torch.device(device)
    need(device.type in {"cpu","cuda"}, "Use CPU or CUDA with deterministic FP32")
    clip_helper = getattr(torch.nn.utils.clip_grad, "_clip_grads_with_norm_", None)
    try:
        clip_source = inspect.getsource(clip_helper) if clip_helper is not None else ""
    except (OSError,TypeError):
        clip_source = ""
    clip_expression = re.sub(r"\s+", "", clip_source)
    epsilon = 1e-6 if "max_norm/(total_norm+1e-6)" in clip_expression else None
    runtime.update(device=str(device),cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                   extra_native_files_sha256=EXTRA_NATIVE,
                   global_clip_helper_sha256=hashlib.sha256(clip_source.encode()).hexdigest(),
                   prospective_clip_epsilon=epsilon,scalar_check=scalar_check(),
                   augmentation_runtime=augmentation_runtime)
    return torch,device,runtime


def rng_snapshot(torch):
    return {"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state().clone(),
            "cuda":[x.clone() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []}


def rng_restore(torch,state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def rng_record(state):
    return {"python":state["python"],"numpy":[state["numpy"][0],state["numpy"][1].tolist(),*state["numpy"][2:]],
            "torch":state["torch"].tolist(),"cuda":[x.tolist() for x in state["cuda"]]}


def download_candidate(cache):
    prefix=f"https://raw.githubusercontent.com/Siuuuers/dl/{native.RETURN_COMMIT}/{native.RETURN_PATH}/"
    manifest=native.download(prefix+"return-manifest.json",cache/"return-manifest.json",native.RETURN_MANIFEST_SHA)
    spec=read(manifest)["models"]["candidate"]
    need(spec["model_sha256"]==native.MODELS["candidate"],"QFL checkpoint declaration differs")
    output=cache/spec["model_file"]
    if not output.exists():
        parts=[]
        for row in spec["parts"]:
            path=native.download(prefix+row["file"],cache/row["file"],row["sha256"])
            need(path.stat().st_size==row["bytes"],"Checkpoint wrapper length differs")
            with ZipFile(path) as archive:
                need(archive.namelist()==[row["member"]],"Checkpoint member inventory differs")
                data=archive.read(row["member"])
            need(len(data)==row["member_bytes"] and hashlib.sha256(data).hexdigest()==row["member_sha256"],
                 "Checkpoint part differs")
            parts.append(data)
        frozen(output,b"".join(parts))
    checked(output,native.MODELS["candidate"])
    need(output.stat().st_size==spec["model_bytes"],"Checkpoint size differs")
    return output


def prepare(work,cache,source,device):
    torch,device,runtime=configure_runtime(device)
    if (work/"selection.json").exists():
        verify_inputs(work,source)
        selected=read(work/"selection.json")
        need(selected["status"]=="prepared", "Selection-unavailable receipt preserved; no automatic seed retry")
        need(read(work/"runtime.json")==runtime,"Prepared runtime differs")
        for kind,row in selected["selected"].items():
            checked(work/"batches"/(kind+".npz"),row["file_sha256"])
        print("Existing verified input selection retained; no new model forwards.",flush=True)
        return
    archive=native.obtain_evidence(cache/"qfl-return")
    plan,payload=native.make_plan(ROOT,archive,source)
    plan["historical_source_models_sha256"]=plan.pop("models_sha256")
    plan.update(protocol=protocol(),recipe_settings=get_recipe(original.RECIPE),models_sha256=protocol()["snapshots"])
    assets=cache/"assets"
    def obtain(row):
        return native.download(f"https://media.githubusercontent.com/media/Siuuuers/dl/{original.r47.SOURCE_INPUTS}/{row['image_source']}",
                               assets/row["image_source"],row["image_sha256"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(obtain,[r for r in plan["entries"] if r["source_kind"]=="original"]))
    original.base.obtain_supplementary(ROOT,assets,plan["entries"])
    for row in plan["entries"]:
        frozen(work/"dataset"/row["image"],checked(assets/row["image_source"],row["image_sha256"]).read_bytes())
        frozen(work/"dataset"/row["label"],payload[row["id"]])
    frozen(work/"dataset/data.yaml",encoded(original.dataset_config(work/"dataset")))
    initializer=native.download(f"https://media.githubusercontent.com/media/Siuuuers/dl/{original.r47.SOURCE_INPUTS}/weights/cassette_lower_epoch173.pt",
                                cache/"initializer.pt",original.INIT)
    candidate=download_candidate(cache/"qfl-return")
    for name,path in zip(SNAPSHOTS,(initializer,candidate)):
        frozen(work/"models"/(name+".pt"),path.read_bytes())
    save(work/"plan.json",plan)
    save(work/"source.json",source)
    save(work/"runtime.json",runtime)
    verify_inputs(work,source)
    select_batches(work,plan,torch,device)


def verify_inputs(work,source):
    plan=read(work/"plan.json")
    need(plan["source"]==source and plan["protocol"]==protocol(),"Prepared source or protocol differs")
    counts=[0,0,0]
    for row in plan["entries"]:
        checked(work/"dataset"/row["image"],row["image_sha256"])
        rows=np.array([list(map(float,l.split())) for l in checked(work/"dataset"/row["label"],row["label_sha256"]).read_text().splitlines() if l.strip()]).reshape(-1,11)
        counts=np.add(counts,[1,len(rows),int(not len(rows))]).tolist()
    need(counts==[142,3999,13],"Original training inventory differs")
    for name,expected in protocol()["snapshots"].items():
        checked(work/"models"/(name+".pt"),expected)
    return plan


def select_batches(work,plan,torch,device):
    from ultralytics.cfg import get_cfg
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.utils.torch_utils import init_seeds
    cfg=get_cfg(overrides={**plan["recipe_settings"],"task":"pose","mode":"train","workers":0})
    folder=work/"dataset"
    init_seeds(46,deterministic=True)
    dataset=build_yolo_dataset(cfg,str(folder/"images/train"),4,original.dataset_config(folder),mode="train",rect=False,stride=32)
    fixture={"roles":{"probe":plan["entries"]},"counts":{"probe":{"train":[142,3999,7259,739,13]}}}
    membership=original.verify_loader(folder,fixture,"probe","train",dataset)
    # The unbound native loader method uses the already constructed native dataset.
    owner=SimpleNamespace(args=cfg,device=device,build_dataset=lambda *args:dataset)
    loader=DetectionTrainer.get_dataloader(owner,str(folder/"images/train"),4,-1,"train")
    need(len(loader)==36,"Native training loader length differs")
    originals={r["id"]:len((folder/r["label"]).read_text().splitlines()) for r in plan["entries"]}
    selected={}; traversed=[]; iterator=iter(loader)
    for index in range(len(loader)):
        before=rng_snapshot(torch)
        batch=next(iterator)
        ids=[Path(p).stem for p in batch["im_file"]]
        counts=torch.bincount(batch["batch_idx"].long(),minlength=len(ids)).tolist()
        one_corner=int(((batch["keypoints"][...,2]>0).sum(-1)==1).sum())
        kind=select_kind(counts,one_corner)
        row={"loader_batch_index":index,"image_ids":ids,"source_front_counts":[originals[x] for x in ids],
             "augmented_front_counts":counts,"one_corner_targets":one_corner,"kind":kind,
             "rng_before_sha256":hashlib.sha256(encoded(rng_record(before))).hexdigest()}
        traversed.append(row)
        if kind is not None and kind not in selected:
            consumed=DetectionTrainer.preprocess_batch(owner,batch)
            arrays={k:v.detach().cpu().numpy() for k,v in consumed.items() if isinstance(v,torch.Tensor)}
            need(arrays["img"].dtype==np.float32 and arrays["img"].shape[0]==4,"Consumed batch differs")
            save_npz(work/"batches"/(kind+".npz"),arrays)
            save(work/"batches"/(kind+"-rng.json.gz"),rng_record(before))
            selected[kind]={**row,"arrays":{k:{"shape":list(v.shape),"dtype":str(v.dtype),"sha256":array_sha(v)} for k,v in arrays.items()},
                            "file_sha256":sha(work/"batches"/(kind+".npz"))}
        if len(selected)==len(BATCH_KINDS):
            break
    status="prepared" if set(selected)==set(BATCH_KINDS) else "selection_unavailable"
    save(work/"selection.json",{"status":status,"seed":46,"membership":membership,"selected":selected,"traversed":traversed,
                                "selection_uses_predictions":False,"model_forwards":0,"optimizer_updates":0})
    print(json.dumps({"status":status,"selected_batches":{k:v["image_ids"] for k,v in selected.items()},"model_forwards":0}),flush=True)
    if status!="prepared":
        raise RuntimeError("A predeclared batch category was absent in the single loader epoch. Selection saved, zero forwards. Do not silently change seed or dataset.")


def parameter_group(name,prefix):
    if not name.startswith(prefix):
        return "shared_features"
    tail=name[len(prefix):]
    if tail.startswith("one2one_"):
        return "one2one_head"
    if tail.startswith("flow_model."):
        return "pose_flow"
    return "one2many_head"


def capture_criterion(model):
    import torch
    criterion=model.init_criterion()
    need(type(criterion).__name__=="E2ELoss" and all(type(getattr(criterion,h)).__name__=="PoseLoss26" for h in BRANCHES),
         "Expected native dual PoseLoss26 heads")
    captures={};handles=[]
    for name in BRANCHES:
        branch=getattr(criterion,name)
        need(branch.class_weights is None,"Expected original single-class, unweighted classification contract")
        need(type(branch.bce) is torch.nn.BCEWithLogitsLoss and branch.bce.reduction=="none"
             and branch.bce.weight is None and branch.bce.pos_weight is None,"Native BCE contract differs")
        captures[name]={}
        def assignment(module,args,kwargs,result,_name=name):
            need("assigned" not in captures[_name],"Repeated native assignment in one graph")
            captures[_name]["assigned"]=tuple(x.detach().clone() for x in result)
        handles.append(branch.assigner.register_forward_hook(assignment,with_kwargs=True))
        class ObservedQFL(torch.nn.Module):
            def __init__(self,original,branch_name):
                super().__init__();self.original=original;self.branch_name=branch_name
            def forward(self,logits,targets):
                record=captures[self.branch_name]
                need("logits" not in record,"Repeated BCE call in one graph")
                base=self.original(logits,targets)
                qfl=focal.quality_focal_terms(logits,targets,2,base)
                record.update(logits=logits,targets=targets,bce=base,qfl=qfl)
                return qfl
        branch.bce=ObservedQFL(branch.bce,name)
    return criterion,captures,handles


def direct_budget(torch,capture,branch,batch,branch_name):
    logits,q=capture["logits"],capture["targets"]
    assigned=capture["assigned"]
    fg=assigned[3].bool()
    need(torch.equal(assigned[2].to(q.dtype),q) and not q.requires_grad,"Native targets changed or are not detached")
    need(q.shape[-1]==1 and bool((q[~fg]==0).all()),"Background target or class count differs")
    denom=q.sum().clamp(min=1)
    scale=branch.hyp.cls*len(batch["img"])/denom
    qloss=capture["qfl"].sum()*scale
    delta=.5*(capture["bce"]-capture["qfl"])[~fg].sum()*scale
    gq=torch.autograd.grad(qloss,logits,retain_graph=True)[0]
    gd=torch.autograd.grad(delta,logits,retain_graph=True)[0]
    need(torch.count_nonzero(gd[fg]).item()==0,"Background intervention changed foreground direct derivatives")
    gm=gq+gd
    p=logits.detach().sigmoid()
    arrays={"logits":logits.detach().cpu().numpy(),"q":q.detach().cpu().numpy(),
            "foreground":fg.cpu().numpy(),"owner":assigned[4].cpu().numpy(),
            "gradient_qfl":gq.detach().cpu().numpy(),"gradient_mixture":gm.detach().cpu().numpy()}
    idx=batch["batch_idx"].long()
    empty=torch.bincount(idx,minlength=len(batch["img"]))==0
    groups={"all":torch.ones_like(fg),"foreground":fg,"foreground_zero_q":fg&(q[...,0]==0),"background":~fg,
            "background_empty_image":(~fg)&empty[:,None],"background_nonempty_image":(~fg)&(~empty[:,None])}
    for lo,hi in zip(SCORE_BINS,SCORE_BINS[1:]):
        groups[f"background_score_{lo:g}_{hi:g}"]=(~fg)&(p[...,0]>=lo)&((p[...,0]<hi) if hi<1 else (p[...,0]<=hi))
    stats={}
    for name,mask in groups.items():
        stats[name]={"anchors":int(mask.sum()),"qfl_loss":float(capture["qfl"][mask].sum().detach()*scale),
                     "qfl_signed_logit_sum":float(gq[mask].sum()),"mixture_signed_logit_sum":float(gm[mask].sum()),
                     "qfl_downward_logit_sum":float(gq[mask].clamp(min=0).sum()),
                     "mixture_downward_logit_sum":float(gm[mask].clamp(min=0).sum())}
    return qloss,delta,arrays,{"branch":branch_name,"raw_target_sum":float(q.sum()),"normalizer":float(denom),
                               "class_gain":float(branch.hyp.cls),"batch_size_multiplier":len(batch["img"]),
                               "foreground_direct_terms_unchanged":True,"groups":stats}


def model_state(model,torch):
    return {"state":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
            "buffers":{k:v.detach().cpu().clone() for k,v in model.named_buffers()},
            "modes":{k:m.training for k,m in model.named_modules()},
            "requires_grad":{k:p.requires_grad for k,p in model.named_parameters()},"rng":rng_snapshot(torch)}


def complete_model_hash(model):
    h=hashlib.sha256()
    for kind,values in (("parameter",model.named_parameters()),("buffer",model.named_buffers())):
        for name,value in sorted(values):
            h.update(kind.encode()+name.encode()+array_sha(value.detach().cpu().numpy()).encode())
    return h.hexdigest()


def restore_state(model,state,torch):
    model.load_state_dict(state["state"],strict=True)
    with torch.no_grad():
        for name,buffer in model.named_buffers():
            buffer.copy_(state["buffers"][name].to(buffer.device))
    for name,module in model.named_modules():
        module.training=state["modes"][name]
    for name,parameter in model.named_parameters():
        parameter.requires_grad_(state["requires_grad"][name])
    rng_restore(torch,state["rng"])
    need(all(torch.equal(v.detach().cpu(),state["state"][k]) for k,v in model.state_dict().items()),"Parameter/buffer restoration differs")
    need({k:m.training for k,m in model.named_modules()}==state["modes"],"Module modes not restored")
    need({k:p.requires_grad for k,p in model.named_parameters()}==state["requires_grad"],"Gradient flags not restored")
    need(all(torch.equal(v.detach().cpu(),state["buffers"][k]) for k,v in model.named_buffers()),"Registered buffer restoration differs")
    need(encoded(rng_record(rng_snapshot(torch)))==encoded(rng_record(state["rng"])),"RNG state not restored")


def collect(work,source,device):
    torch,device,runtime=configure_runtime(device)
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    plan=verify_inputs(work,source)
    need(runtime==read(work/"runtime.json"),"Runtime changed after native input preprocessing")
    selection=read(work/"selection.json")
    need(selection["status"]=="prepared" and set(selection["selected"])==set(BATCH_KINDS),"Both predeclared batch kinds are required")
    need(not (work/"observations").exists() and not (work/"summary.json").exists(),"Existing partial or complete diagnostic preserved; use a fresh base")
    summaries=[];forward_count=0;gradient_count=0;logit_count=0
    forward_rng=rng_snapshot(torch)
    save(work/"forward-rng.json.gz",rng_record(forward_rng))
    for snapshot in SNAPSHOTS:
        model=YOLO(str(work/"models"/(snapshot+".pt"))).model.float().to(device)
        model.args=get_cfg(overrides={**plan["recipe_settings"],"task":"pose","mode":"train","workers":0})
        need(model.args.freeze in (None,0),"Native frozen-layer recipe differs")
        head=model.model[-1]
        need(type(head).__name__=="Pose26" and head.reg_max==1 and head.nc==1 and list(head.kpt_shape)==[2,3],"Model architecture differs")
        need(not any(".dfl." in n for n,_ in model.named_parameters()),"Unexpected frozen DFL parameters need native trainer handling")
        need(all(p.grad is None for p in model.parameters()),"Unexpected existing parameter gradients")
        base=model_state(model,torch)
        before_hash=complete_model_hash(model)
        for kind in BATCH_KINDS:
            restore_state(model,base,torch)
            model.train()
            for parameter in model.parameters():
                parameter.requires_grad_(True)
            rng_restore(torch,forward_rng)
            path=checked(work/"batches"/(kind+".npz"),selection["selected"][kind]["file_sha256"])
            with np.load(path,allow_pickle=False) as cached:
                need(set(cached.files)==set(selection["selected"][kind]["arrays"]),"Batch tensor keys differ")
                batch={}
                for name in cached.files:
                    need(array_sha(cached[name])==selection["selected"][kind]["arrays"][name]["sha256"],"Consumed tensor differs")
                    batch[name]=torch.from_numpy(cached[name].copy()).to(device)
            names,parameters=zip(*model.named_parameters())
            prefix=f"model.{len(model.model)-1}."
            groups=[parameter_group(n,prefix) for n in names]
            criterion,captures,handles=capture_criterion(model)
            criterion.updates=0 if snapshot=="initializer" else model.args.epochs-1
            criterion.o2m=criterion.o2m_copy if criterion.updates==0 else criterion.decay(criterion.updates)
            criterion.o2o=max(criterion.total-criterion.o2m,0)
            weights={"one2many":criterion.o2m,"one2one":criterion.o2o}
            need(all(math.isclose(weights[h],protocol()["branch_context"][snapshot][h],rel_tol=0,abs_tol=1e-15)
                     for h in BRANCHES),"Native branch schedule context differs")
            calls=[]
            handles.append(model.register_forward_pre_hook(lambda module,args:calls.append(list(args[0].shape))))
            gradients=[];arrays={};budgets={};losses={};state_changed=None
            try:
                predictions=model(batch["img"])
                need(len(calls)==1 and isinstance(predictions,dict) and all(h in predictions for h in BRANCHES),"One TRAIN-mode dual-head forward required")
                need(all(x.requires_grad for x in predictions["one2many"]["feats"])
                     and all(not x.requires_grad for x in predictions["one2one"]["feats"]),"Native training-only feature detachment differs")
                components=[];branch_vectors={}
                for name in BRANCHES:
                    branch=getattr(criterion,name)
                    vector,_=branch.loss(predictions[name],batch)
                    branch_vectors[name]=vector
                    need(vector.shape==(6,) and bool(torch.isfinite(vector).all()),"Native six-component pose loss differs or is nonfinite")
                    cls,delta,raw,budget=direct_budget(torch,captures[name],branch,batch,name)
                    need(torch.allclose(vector[3],cls,rtol=3e-6,atol=1e-6),"Native classification gain/normalizer/batch factor differs")
                    components.extend((cls,delta,vector[[0,4]].sum(),vector[[1,2,5]].sum()))
                    arrays.update({name+"/"+k:v for k,v in raw.items()})
                    budgets[name]=budget
                    losses[name]={"native_qfl_loss_vector":vector.detach().cpu().tolist(),"background_delta":float(delta.detach()),
                                  "assigner":{k:getattr(branch.assigner,k) for k in ("topk","topk2","alpha","beta")}}
                for component in components:
                    values=torch.autograd.grad(component,parameters,retain_graph=True,allow_unused=True)
                    need(all(v is None or bool(torch.isfinite(v).all()) for v in values),"Nonfinite parameter derivative")
                    gradients.append([None if v is None else v.detach().cpu().contiguous() for v in values])
                connected=np.array([[values[pi] is not None for values in gradients]
                                    for pi in range(len(parameters))],dtype=bool)
                grams=np.zeros((len(parameters),8,8),dtype=np.float64)
                for pi in range(len(parameters)):
                    rows=[None if values[pi] is None else values[pi].reshape(-1).double() for values in gradients]
                    for i in range(8):
                        for j in range(i,8):
                            value=0. if rows[i] is None or rows[j] is None else float(torch.dot(rows[i],rows[j]))
                            grams[pi,i,j]=grams[pi,j,i]=value
                shared=[i for i,g in enumerate(groups) if g=="shared_features"]
                need(shared and not connected[shared,4:6].any() and np.count_nonzero(grams[shared,4:6,:])==0,
                     "One2one classification or background delta reached shared features")
                state_changed=[k for k,v in model.named_buffers() if not torch.equal(v.detach().cpu(),base["buffers"][k])]
                need(all(torch.equal(p.detach().cpu(),base["state"][k]) for k,p in model.named_parameters()),"Frozen parameters changed")
                need(all(p.grad is None for p in parameters),"autograd.grad unexpectedly accumulated .grad")
                arrays["parameter_gram"]=grams
                arrays["parameter_connected"]=connected
                native_total_vector=sum(branch_vectors[h]*weights[h] for h in BRANCHES)
                native_total=native_total_vector.sum()
                reconstructed=sum(components[i]*coefficients(weights)["qfl"][i] for i in range(8))
                need(torch.allclose(native_total,reconstructed,rtol=3e-6,atol=1e-5),"Native weighted scalar differs from component decomposition")
                scalars={name:float(sum(components[i]*c[i] for i in range(8)).detach())
                         for name,c in coefficients(weights).items()}
                result={"snapshot":snapshot,"batch_kind":kind,"image_ids":selection["selected"][kind]["image_ids"],
                        "branch_weights":weights,"branch_losses":losses,"direct_logit_budgets":budgets,
                        "gradient_summary":gram_summary(grams,groups,weights,runtime["prospective_clip_epsilon"],connected),
                        "scalar_objectives":scalars,"native_weighted_loss_vector":native_total_vector.detach().cpu().tolist(),
                        "weighted_scalar_component_identity":True,"one2one_shared_classification_disconnected":True,
                        "parameter_names":list(names),"parameter_groups":groups,
                        "components":list(COMPONENTS),"temporary_changed_buffers":state_changed,
                        "one2one_classification_shared_gradient_zero":True,"model_forwards":len(calls),
                        "parameter_gradient_calls":8,"logit_gradient_calls":4,"optimizer_updates":0,
                        "input_sha256":selection["selected"][kind]["arrays"]["img"]["sha256"]}
                del components,predictions,vector,cls,delta,gradients,captures,component,values,rows,branch_vectors,native_total,native_total_vector,reconstructed
            finally:
                for handle in handles:
                    handle.remove()
                # All requested gradients are collected before touching BN buffers.
                restore_state(model,base,torch)
            del criterion,branch
            gc.collect()
            need(complete_model_hash(model)==before_hash,"Final frozen state differs")
            result.update(state_sha256_before=before_hash,state_sha256_after=complete_model_hash(model),
                          complete_state_restored=True,source=source)
            folder=work/"observations"/(snapshot+"-"+kind)
            save_npz(folder/"raw.npz",arrays)
            result["raw_sha256"]=sha(folder/"raw.npz")
            save(folder/"record.json",result)
            summaries.append({k:result[k] for k in ("snapshot","batch_kind","branch_weights","gradient_summary","model_forwards","parameter_gradient_calls","logit_gradient_calls","complete_state_restored")})
            forward_count+=1;gradient_count+=8;logit_count+=4
            print(json.dumps({"completed":snapshot+"/"+kind,"model_forwards":forward_count,"optimizer_updates":0}),flush=True)
        del model,base
        if device.type=="cuda":
            torch.cuda.empty_cache()
    need((forward_count,gradient_count,logit_count)==(4,32,16),"Execution count differs")
    save(work/"summary.json",{"schema":"training-batch-r92-result-v1","status":"completed","source":source,
         "protocol":protocol(),"runtime":runtime,"graphs":summaries,"model_forwards":forward_count,
         "parameter_gradient_calls":gradient_count,"logit_gradient_calls":logit_count,"optimizer_updates":0,
         "training_result":False,"automatic_promotion":False})


def verify(work,source):
    verify_inputs(work,source)
    summary=read(work/"summary.json")
    need(summary["status"]=="completed" and summary["source"]==source and summary["protocol"]==protocol(),"Result provenance differs")
    need((summary["model_forwards"],summary["parameter_gradient_calls"],summary["logit_gradient_calls"],summary["optimizer_updates"])==(4,32,16,0),"Executed counts differ")
    selection=read(work/"selection.json");checks=[]
    for snapshot in SNAPSHOTS:
        for kind in BATCH_KINDS:
            folder=work/"observations"/(snapshot+"-"+kind)
            record=read(folder/"record.json")
            need(record["complete_state_restored"] and record["state_sha256_before"]==record["state_sha256_after"],"State restoration receipt differs")
            checked(work/"batches"/(kind+".npz"),selection["selected"][kind]["file_sha256"])
            with np.load(checked(folder/"raw.npz",record["raw_sha256"]),allow_pickle=False) as raw:
                result=gram_summary(raw["parameter_gram"],record["parameter_groups"],record["branch_weights"],summary["runtime"]["prospective_clip_epsilon"],raw["parameter_connected"])
                need(result==record["gradient_summary"],"Gram summary replay differs")
                errors={}
                for h in BRANCHES:
                    z=raw[h+"/logits"].astype(np.float64);q=raw[h+"/q"].astype(np.float64);fg=raw[h+"/foreground"]
                    p=1/(1+np.exp(-z));b=np.maximum(z,0)-z*q+np.log1p(np.exp(-np.abs(z)))
                    observed=record["direct_logit_budgets"][h]
                    scale=observed["class_gain"]*observed["batch_size_multiplier"]/observed["normalizer"]
                    gq=(p-q)*((p-q)**2+2*p*(1-p)*b)*scale
                    gm=np.where(fg[...,None],gq,.5*(gq+(p-q)*scale))
                    errs=[float(np.abs(g-raw[h+"/"+n]).max()) for g,n in ((gq,"gradient_qfl"),(gm,"gradient_mixture"))]
                    need(all(np.allclose(g,raw[h+"/"+n],rtol=2e-5,atol=1e-7) for g,n in ((gq,"gradient_qfl"),(gm,"gradient_mixture"))),"Saved direct derivatives differ from independent NumPy formula")
                    need(np.array_equal(raw[h+"/gradient_qfl"][fg],raw[h+"/gradient_mixture"][fg]),"Foreground derivative changed")
                    errors[h]=max(errs)
            checks.append({"snapshot":snapshot,"batch_kind":kind,"numpy_derivative_max_abs_errors":errors,"gram_replay":True})
    inventory={}
    members={}
    for name in ("plan.json","source.json","runtime.json","selection.json","summary.json","forward-rng.json.gz"):
        members[name]=work/name
    for directory in ("batches","observations"):
        members.update({str(p.relative_to(work)):p for p in (work/directory).rglob("*") if p.is_file()})
    for row in read(work/"plan.json")["entries"]:
        members["dataset/"+row["label"]]=work/"dataset"/row["label"]
    for name in source["files_sha256"]:
        members["source/"+name]=ROOT/name
    inventory={name:{"sha256":sha(p),"bytes":p.stat().st_size} for name,p in sorted(members.items())}
    save(work/"inventory.json",inventory)
    members["inventory.json"]=work/"inventory.json"
    archive=work/(PREFIX+"-results.zip")
    if not archive.exists():
        with ZipFile(archive,"x",compression=ZIP_DEFLATED,compresslevel=6) as output:
            for name,path in sorted(members.items()):
                output.writestr(name,path.read_bytes())
    with ZipFile(archive) as output:
        need(len(output.namelist())==len(members) and output.testzip() is None,"Archive integrity differs")
        for name,path in members.items():
            need(hashlib.sha256(output.read(name)).hexdigest()==sha(path),"Archived member differs")
    receipt={"schema":"training-batch-r92-verification-v1","status":"passed","source":source,"checks":checks,
             "archive_sha256":sha(archive),"archive_bytes":archive.stat().st_size,"inventory_files":len(inventory),
             "verification_model_forwards":0,"verification_optimizer_updates":0,
             "scope":"Replay direct-logit formulas and recorded Gram summaries; no model or parameter-backward rerun."}
    save(work/"verification.json",receipt)
    wrapping.PREFIX=PREFIX;wrapping.ARCHIVE_NAME=PREFIX+"-results.zip"
    wrapping.UPLOAD_NAME=PREFIX+"-upload.zip";wrapping.MANIFEST_NAME=PREFIX+"-return-manifest.json"
    packaged=wrapping.package(work)
    save(work/"download.json",packaged)
    print(json.dumps({"status":"passed","download_path":packaged["download_path"],"parts":packaged["part_count"]}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("self-check","prepare","run","verify"))
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--work",type=Path)
    parser.add_argument("--cache-dir",type=Path)
    parser.add_argument("--source-commit")
    parser.add_argument("--script-sha256")
    parser.add_argument("--device",default="auto")
    args=parser.parse_args()
    if args.action=="self-check":
        print(json.dumps(scalar_check(),sort_keys=True));return
    need(args.work is not None and args.cache_dir is not None,"Separate work and cache folders required")
    work,cache,root=args.work.resolve(),args.cache_dir.resolve(),args.root.resolve()
    for left,right in ((work,cache),(work,root),(cache,root)):
        need(left!=right and left not in right.parents and right not in left.parents,"Source, work and cache cannot nest")
    source=source_identity(root,args.source_commit,args.script_sha256)
    work.mkdir(parents=True,exist_ok=True);cache.mkdir(parents=True,exist_ok=True)
    if args.action=="prepare":prepare(work,cache,source,args.device)
    elif args.action=="run":collect(work,source,args.device)
    else:verify(work,source)


if __name__=="__main__":
    main()

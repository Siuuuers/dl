"""R139 exact-continuation overlay, separately versioned from the immutable source."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import inspect
import json
import math
from pathlib import Path
import os
import shutil
import sys
import textwrap
import uuid

import r139_checkpoint_store as disk
import r139_exact_state as exact

REV = "ecac5cb40ffa6524807f665dabad4ed68c555c91"
DRIVER = "fa357ebd3d2c6a4b83cdfb54fa46359d25d790c56e7d8ffbd5049a2907f03d7a"
OVERLAY = ("r139_resume.py","r139_exact_state.py","r139_checkpoint_store.py","resume_augmentation_seed_r124.py")

def hashes():
    return {n: disk.filehash(Path(__file__).parent/n) for n in OVERLAY}

def replace(src, old, new):
    disk.need(src.count(old) == 1, "Pinned R139 anchor changed: "+old)
    return src.replace(old, new, 1)

def state_digests(state):
    import torch
    def hash_value(x):
        h = hashlib.sha256()
        def token(s):
            b = s.encode()
            h.update(len(b).to_bytes(8, "big")); h.update(b)
        def walk(x):
            token(type(x).__name__ if not isinstance(x, torch.Tensor) else "Tensor")
            if isinstance(x, torch.Tensor):
                t = x.detach().cpu().contiguous()
                token(str(t.dtype)); token(repr(tuple(t.shape)))
                h.update(t.reshape(-1).view(torch.uint8).numpy())
            elif isinstance(x, dict):
                token(str(len(x)))
                for key in sorted(x, key=lambda k: (type(k).__name__, str(k))):
                    walk(key); walk(x[key])
            elif isinstance(x, (list, tuple)):
                token(str(len(x)))
                for item in x:
                    walk(item)
            elif x is None or type(x) in (str, int, float, bool):
                token(repr(x))
            else:
                raise TypeError(type(x))
        walk(x)
        return h.hexdigest()
    return {k: hash_value(v) for k, v in state.items()}

class Control:
    def __init__(self, storage, role, *, test=None):
        self.storage, self.role, self.test = storage, role, test
        self.restored = self.arch = None
        self.witness = {}
        self.elapsed = 0

    def initialize(self, progress, budget, out, plan):
        self.budget, self.out = budget, out
        disk.need(progress["recipe"]["epochs"] == 200 and progress["recipe"]["close_mosaic"] == 0,
                  "Recovery supports only the pinned R139 training recipe")
        self.identity = {k: progress[k] for k in ("role","source","staging_sha256","runtime","recipe","initializer_source","gates")}
        self.identity.update(overlay=hashes(), schedule=plan["slot_schedule"]["sha256"])
        if self.role == "candidate" and not self.test:
            self.identity["reference_trace"] = disk.filehash(out.parent/"reference"/"consumed-batches.jsonl")
        epoch = {"baseline":0,"fork1":1,"fork3":3}.get(self.test)
        if epoch != 0:
            self.arch = disk.select(self.storage, self.identity, epoch)
        if self.test and epoch:
            disk.need(self.arch is not None, "Required proof checkpoint unavailable")
        if self.arch:
            self.restored, old = disk.load(self.arch, out, budget, defer_fit=True)
            for key in ("batches","images","steps","epochs","optimizer_batch_indices","updated",
                        "model_forward_calls","target_coverage"):
                progress[key] = old[key]
            self.expected_initializer = old["initial_state_sha256"]

    def prepare(self, trainer):
        disk.need(trainer.args.workers == 0 and trainer.args.time is None, "Requires workers=0 and no time limiter")
        if self.restored is not None:
            disk.materialize_fit(self.out, trainer.save_dir)
        exact.prepare_loaders(trainer)

    def restore(self, trainer, progress, sampling, observation, targets, expected):
        if self.restored is None:
            return -1
        import torch
        from quality_focal_r61 import make_criterion
        from rotation_trace_r127 import _private_state
        disk.need(progress["initial_state_sha256"] == self.expected_initializer, "Fresh initializer differs")
        trainer.fixed_criterion = make_criterion(trainer.model, 2)
        trainer.model.criterion = trainer.fixed_criterion
        exact.restore(trainer, self.restored, sampling)
        disk.need(observation._index == 0 and not observation._pending and observation._active is None,
                  "Observer not fresh")
        disk.need(not targets.pending and targets.active is None, "Target observer not fresh")
        disk.need(_private_state(observation._compose) == self.restored["observer_private"], "Restored private RNG differs")
        observation._index = progress["images"]
        observation._last_private_after = self.restored["observer_private"]
        if expected is not None:
            for i in range(progress["batches"]):
                row = json.loads(expected.readline())
                disk.need(row["batch_index"] == i, "Reference trace cursor differs")
        if self.test:
            self.witness[f"boundary-{self.restored['epoch']}"] = state_digests(
                self.state(trainer, progress, sampling, observation, targets))
        step = self.restored["last_step"]
        self.restored = None
        print("Restored exact state at epoch",len(progress["epochs"]),flush=True)
        return step

    def state(self, trainer, progress, sampling, observation, targets):
        from real_front_slots_r139 import validate_state
        disk.need(not observation._pending and observation._active is None and not targets.pending
                  and targets.active is None and observation._index == progress["images"], "Observer boundary differs")
        slot = sampling.state()
        validate_state(slot, sampling.schedule, sampling.role, complete_passes=len(progress["epochs"]))
        state = exact.capture(trainer, progress["optimizer_batch_indices"][-1], committed_epoch=len(progress["epochs"]))
        state.update(observer_private=observation._last_private_after, slot_sampling=slot)
        return state

    def preforward(self, trainer, progress):
        if self.test and progress["batches"] in (36,108):
            named = {k:p.grad for k,p in trainer.model.named_parameters() if p.grad is not None}
            disk.need(named, "Proof requires pending gradients")
            self.witness[f"pre-forward-{progress['batches']}"] = state_digests({"grads":named})

    def on_save(self, trainer, progress, sampling, observation, targets, test_done):
        epoch = len(progress["epochs"])
        if epoch == 200:
            return
        disk.validate_progress(progress, self.budget)
        state = self.state(trainer, progress, sampling, observation, targets)
        if self.test:
            self.witness[f"boundary-{epoch}"] = state_digests(state)
            if self.test != "baseline":
                if epoch == {"fork1":2,"fork3":4}[self.test]:
                    raise test_done()
                return
        disk.publish(self.storage,self.out,self.identity,state,progress)
        if not self.test:
            disk.retain_latest(self.storage,self.identity,2)
        if self.test == "baseline" and epoch == 4:
            raise test_done()

    def finish_test(self, progress):
        path = self.out.parent/f"r139-proof-{self.role}-{self.test}.json"
        disk.flush(path,disk.encoded({"test":self.test,"identity":self.identity,"witness":self.witness,
                                      "steps":progress["optimizer_batch_indices"],"epochs":progress["epochs"]}))

def patched_source(original, proof=False):
    src = original
    if proof:
        src = replace(src,'    if role == "candidate":\n        verify_run(root, work, plan, "reference", mode, current)',
                      '    # Proof uses uninterrupted same-role comparison, not the measured pair.\n    if False:\n        verify_run(root, work, plan, "reference", mode, current)')
        src = replace(src,'if role == "candidate" else None\n    started_at', 'if False else None\n    started_at')
    src = replace(src,'    started_at = time.monotonic()', '    CONTROL.initialize(progress, budget, out, plan)\n    started_at = time.monotonic()')
    src = replace(src,'    class Trainer(PoseTrainer):','''    class TestDone(Exception):
        pass
    class Trainer(PoseTrainer):
        _do_train = LOOP
        def reject_recovery(self, epoch):
            need(self.loss is None or bool(torch.isfinite(self.loss).all()), 'Nonfinite loss; saved checkpoint preserved')
            need(self.fitness is None or ISFINITE(self.fitness), 'Nonfinite fitness; saved checkpoint preserved')
            return False
        def restore_exact_boundary(self):
            return CONTROL.restore(self, progress, sampling, observation, targets, expected)''')
    src = replace(src,'            init_seeds(settings["seed"], deterministic=True)',
                  '            CONTROL.prepare(self)\n            init_seeds(settings["seed"], deterministic=True)')
    src = replace(src,'            result = super().preprocess_batch(batch)',
                  '            CONTROL.preforward(self, progress)\n            result = super().preprocess_batch(batch)')
    src = replace(src,'            if backup is not None:\n                backup.saved_epoch(out, progress, trace, sampling.state())',
                  '            CONTROL.on_save(self, progress, sampling, observation, targets, TestDone)')
    src = replace(src,'    trace = (out / "consumed-batches.jsonl").open("x")',
                  '    trace = (out / "consumed-batches.jsonl").open("a" if CONTROL.arch else "x")')
    src = replace(src,'    except PilotDone:', '    except TestDone:\n        CONTROL.finish_test(progress)\n        return\n    except PilotDone:')
    src = replace(src,'    progress["backup"] = {"enabled": backup is not None, "directory": str(backup.folder) if backup else None,\n                          "partial_optimizer_resume_supported": False, "automatic_restore_supported": False}',
                  '    progress["backup"] = {"enabled": True, "directory": str(CONTROL.storage),\n                          "partial_optimizer_resume_supported": True, "automatic_restore_supported": True, "overlay": hashes()}')
    return src

def bind_train(original, control):
    from ultralytics.engine.trainer import BaseTrainer
    src = patched_source(textwrap.dedent(inspect.getsource(original)),bool(control.test))
    ns = dict(original.__globals__, CONTROL=control, LOOP=exact.native_loop(BaseTrainer),ISFINITE=math.isfinite,hashes=hashes)
    exec(compile(src,inspect.getsourcefile(original)+":r139-exact-overlay","exec"),ns)
    return ns["train"]

# Persist exact completed artifacts independently of partial checkpoints. No
# symlinks, path expansion or pickle deserialization in this layer.
COMPLETE_FILES=("receipt.json","progress.json","consumed-batches.jsonl","fit/results.csv","fit/args.yaml","fit/weights/last.pt")
def persist_completed(out, storage):
    if storage.exists():
        check_completed(storage)
        disk.need((out/"receipt.json").read_bytes()==(storage/"receipt.json").read_bytes(), "Conflicting completed receipt")
        return
    tmp=storage.with_name(storage.name+".pending-"+uuid.uuid4().hex)
    tmp.mkdir(parents=True)
    files={}
    for n in COMPLETE_FILES:
        src=out/n
        dst=tmp/n
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
        files[n]=disk.filehash(src)
        disk.need(disk.filehash(dst)==files[n],"Completed copy bytes differ")
    disk.flush(tmp/"manifest.json",disk.encoded({"schema":"r139-completed-arm-v1","overlay":hashes(),"files":files}))
    check_completed(tmp)
    tmp.rename(storage)

def check_completed(storage):
    manifest=json.loads((storage/"manifest.json").read_bytes())
    disk.need(manifest["schema"]=="r139-completed-arm-v1" and manifest["overlay"]==hashes()
              and set(manifest["files"])==set(COMPLETE_FILES),"Completed manifest identity differs")
    for n,h in manifest["files"].items():
        disk.need(not (storage/n).is_symlink() and disk.filehash(storage/n)==h,"Completed bytes differ: "+n)

def restore_completed(storage,out):
    if not storage.exists(): return False
    check_completed(storage)
    disk.need(not out.exists(),"Existing work must be preserved first")
    for n in COMPLETE_FILES:
        dst=out/n; dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(storage/n,dst)
        disk.need(disk.filehash(dst)==disk.filehash(storage/n),"Restored completed bytes differ")
    return True

def run(args):
    sys.path.insert(0,str(args.root/"scripts"))
    import run_training_real_r139 as r
    r.source_check(args.root,REV,DRIVER)
    plan=r.data.verify_stage(args.root,args.work,args.archive)
    out=args.work/args.role
    storage=args.backup/("proof" if args.test else "epochs")/args.role
    complete=args.backup/"completed"/args.role
    runtime=r.get_runtime("0")
    if not args.test:
        marker=json.loads((args.backup/"proof-passed.json").read_bytes())
        disk.need(marker["runtime"]==runtime and marker["overlay"]==hashes()
                  and marker["roles"]==["reference","candidate"] and marker["exact_input_and_state"],
                  "Same-runtime two-role continuation test has not passed")
        proof_dir=args.backup/"proof-attempts"/marker["proof"]
        for role in ("reference","candidate"):
            files=marker["results"][role]["proof_receipts"]
            disk.need(set(files)=={"baseline","fork1","fork3"}, "Proof receipt inventory differs")
            for branch,digest in files.items():
                disk.need(disk.filehash(proof_dir/f"r139-proof-{role}-{branch}.json")==digest,
                          "Stored exact proof receipt differs")
        if (out/"receipt.json").exists():
            r.verify_run(args.root,args.work,plan,args.role,"train",runtime)
            persist_completed(out,complete)
            return
        if out.exists():
            out.rename(out.with_name(out.name+"-preserved-"+uuid.uuid4().hex))
        if restore_completed(complete,out):
            r.verify_run(args.root,args.work,plan,args.role,"train",runtime)
            print("Restored finalized verified arm",args.role,flush=True)
            return
    else:
        disk.need(not out.exists(),"Proof output exists; preserve first")
    ctl=Control(storage,args.role,test=args.test)
    bind_train(r.train,ctl)(args.root,args.work,args.archive,args.role,"train",backup_dir=None)
    if not args.test:
        r.verify_run(args.root,args.work,plan,args.role,"train",runtime)
        persist_completed(out,complete)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","work","archive","backup"):
        p.add_argument("--"+k,type=lambda x:Path(x).resolve(),required=True)
    p.add_argument("--role",choices=("reference","candidate"),required=True)
    p.add_argument("--test",choices=("baseline","fork1","fork3"))
    args=p.parse_args()
    disk.need(all(x!=y and not x.is_relative_to(y) and not y.is_relative_to(x)
                  for i,x in enumerate((args.root,args.work,args.backup)) for y in (args.root,args.work,args.backup)[:i]),
              "Source, work and backup must be separate")
    run(args)

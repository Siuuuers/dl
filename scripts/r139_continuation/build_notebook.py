from pathlib import Path
import base64,hashlib,json

root=Path(__file__).parent
original=root/'original.ipynb'
if not original.exists(): original=root.parents[1]/'notebooks/baomai_training_real_r139.ipynb'
nb=json.loads(original.read_text())
def get(i): return ''.join(nb['cells'][i]['source'])
def put(i,s): nb['cells'][i]['source']=s.splitlines(keepends=True)
def replace(s,a,b):
 assert s.count(a)==1,a
 return s.replace(a,b,1)

put(0,'# R139 fixed-photo comparison: exact continuation gate\n\nThis independent version starts fresh from the same initializer because the native epoch-33 checkpoint does not contain recoverable full FP32 training state. Source, data, optimizer budget and scoring stay fixed. The full training switch starts the measured arms only after a same-runtime two-role restored-versus-uninterrupted proof. Every nonfinal epoch saves recoverable state to Drive with trace and committed counters. A completed arm is archived separately for subsequent runtime replacement. Do not mix this directory with the original run.\n\n'+get(0).replace('An interrupted partial arm must restart from the shared initializer; this notebook does not resume partial optimization.','The original native checkpoint cannot resume; the separate continuation overlay must pass its exact gate before use.'))
s=get(2)
s=replace(s,'/content/baomai-training-real-r139"','/content/baomai-training-real-r139-resumable-v1"')
s=replace(s,'mounted / "baomai-training-real-r139"','mounted / "baomai-training-real-r139-resumable-v1"')
# Pin overlay bytes in the notebook, same immutable original source as before.
files={n:(hashlib.sha256((root/n).read_bytes()).hexdigest(),base64.b64encode((root/n).read_bytes()).decode()) for n in ('r139_resume.py','r139_exact_state.py','r139_checkpoint_store.py','resume_augmentation_seed_r124.py')}
s += '\n# Independently hashed continuation overlay (original source remains unchanged).\nimport base64\nOVERLAY_FILES = '+repr(files)+'\nOVERLAY=BASE / "continuation-overlay"\nOVERLAY.mkdir(exist_ok=True)\nfor name,(digest,payload) in OVERLAY_FILES.items():\n    p=OVERLAY/name\n    raw=base64.b64decode(payload,validate=True)\n    assert hashlib.sha256(raw).hexdigest()==digest\n    if not p.exists(): p.write_bytes(raw)\n    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest\nsys.path.insert(0,str(OVERLAY))\nimport r139_resume as continuation\nassert continuation.hashes()=={n:v[0] for n,v in OVERLAY_FILES.items()}\nRECOVERY=BACKUP / "exact-continuation-v1"\nRECOVERY.mkdir(exist_ok=True)\n\ndef restore_gates(mode):\n    for role in ("reference","candidate"):\n        name=mode+"-"+role\n        out=WORK/name\n        saved=RECOVERY/"gates"/name\n        if (out/"receipt.json").is_file(): continue\n        if out.exists(): out.rename(out.with_name(out.name+"-preserved-"+__import__("uuid").uuid4().hex))\n        continuation.restore_completed(saved,out)\n\ndef persist_gates(mode):\n    for role in ("reference","candidate"):\n        name=mode+"-"+role\n        continuation.persist_completed(WORK/name,RECOVERY/"gates"/name)\n'
put(2,s)
put(1,'## 1. Mount Drive and verify the published source and overlay\n\nSeparate fixed paths allow restoration on a fresh VM. All previous R139 native evidence remains untouched.\n')
s=get(4);s=replace(s,'    run(command("run-pair", "--mode", "cpu-pilot", "--archive", ARCHIVE, "--backup-dir", CHECKPOINT_BACKUP))','    restore_gates("cpu-pilot")\n    run(command("run-pair", "--mode", "cpu-pilot", "--archive", ARCHIVE, "--backup-dir", CHECKPOINT_BACKUP))');s=replace(s,'    retain_delivery("cpu-pilot")','    persist_gates("cpu-pilot")\n    retain_delivery("cpu-pilot")');put(4,s)
s=get(6);s=replace(s,'    run(command("run-pair", "--mode", "gpu-pilot", "--archive", ARCHIVE, "--backup-dir", CHECKPOINT_BACKUP))','    restore_gates("gpu-pilot")\n    run(command("run-pair", "--mode", "gpu-pilot", "--archive", ARCHIVE, "--backup-dir", CHECKPOINT_BACKUP))');s=replace(s,'    retain_delivery("gpu-pilot")','    persist_gates("gpu-pilot")\n    retain_delivery("gpu-pilot")');put(6,s)
put(7,'## 4. Validate exact GPU continuation, then start or continue the measured pair\n\nThe proof runs each role uninterrupted through four passes and separately restores epochs 1 and 3 in fresh processes. It verifies every consumed batch row and each training-state component. The candidate proof is a same-role comparison, not the final cross-role pairing test. It uses the exact 200-pass schedule and stops early only for proof. The original final evaluation gates remain unchanged. Set RUN_FULL_TRAINING to start the measured pair only once the proof passes. The same runtime signature and overlay hashes are mandatory on reconnect.\n')
put(8,'''RUN_FULL_TRAINING = True #@param {type:"boolean"}
import itertools,uuid,fcntl

def continuation_command(backup,role,*extra):
    verify_source()
    return [sys.executable,"-B",OVERLAY/"r139_resume.py","--root",SOURCE,"--work",WORK,
            "--archive",ARCHIVE,"--backup",backup,"--role",role,*extra]

with evidence_guard("exact-continuation"), (BASE/"continuation.lock").open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    marker=RECOVERY/"proof-passed.json"
    if not marker.exists():
        proof=RECOVERY/"proof-attempts"/uuid.uuid4().hex
        proof.mkdir(parents=True)
        local=BASE/"proof-local"/proof.name
        local.mkdir(parents=True)
        signatures=[]
        results={}
        for role in ("reference","candidate"):
            out=WORK/role
            if out.exists(): out.rename(local/(role+"-preserved"))
            receipts={}
            for branch in ("baseline","fork1","fork3"):
                result_path=WORK/f"r139-proof-{role}-{branch}.json"
                if result_path.exists(): result_path.rename(local/(result_path.name+".preserved"))
                run(continuation_command(proof,role,"--test",branch))
                receipts[branch]=json.loads(result_path.read_bytes())
                shutil.copyfile(result_path,proof/result_path.name)
                out.rename(local/(role+"-"+branch))
                original_trace=local/(role+"-"+branch)/"consumed-batches.jsonl"
                archived_trace=proof/f"{role}-{branch}-consumed-batches.jsonl"
                shutil.copyfile(original_trace,archived_trace)
                assert hashlib.sha256(original_trace.read_bytes()).digest()==hashlib.sha256(archived_trace.read_bytes()).digest()
            baseline=receipts["baseline"]
            assert baseline["epochs"]==[1,2,3,4]
            signatures.append(baseline["identity"]["runtime"])
            for branch,saved,end,updates in (("fork1",1,2,[41,49,58,68]),("fork3",3,4,[110,126,142])):
                restored=receipts[branch]
                assert restored["identity"]==baseline["identity"] and restored["epochs"]==list(range(1,end+1))
                assert [i for i in restored["steps"] if i>=saved*36]==updates
                assert restored["steps"]==[i for i in baseline["steps"] if i<end*36]
                for key in (f"boundary-{saved}",f"pre-forward-{saved*36}",f"boundary-{end}"):
                    if restored["witness"][key]!=baseline["witness"][key]:
                        raise RuntimeError(f"State mismatch {role} {branch} {key}: "+str([k for k,v in restored["witness"][key].items() if baseline["witness"][key].get(k)!=v]))
                with (local/(role+"-baseline")/"consumed-batches.jsonl").open("rb") as a, (local/(role+"-"+branch)/"consumed-batches.jsonl").open("rb") as b:
                    for i,(x,y) in enumerate(itertools.zip_longest(itertools.islice(a,end*36),b)):
                        if x!=y: raise RuntimeError(f"Exact consumed input mismatch {role} {branch} batch {i}")
            results[role]={"proof_receipts":{b:hashlib.sha256((proof/f"r139-proof-{role}-{b}.json").read_bytes()).hexdigest() for b in receipts},"boundaries":[1,3],"input_mismatches":0}
        assert signatures[0]==signatures[1]
        marker_data={"schema":"r139-exact-proof-v1","roles":["reference","candidate"],"runtime":signatures[0],"overlay":continuation.hashes(),"exact_input_and_state":True,"results":results,"proof":proof.name}
        pending=marker.with_name(marker.name+".pending-"+proof.name)
        continuation.disk.flush(pending,continuation.disk.encoded(marker_data))
        assert json.loads(pending.read_bytes())==marker_data
        pending.replace(marker)
        print("Both same-runtime exact continuation proofs passed. No measured arm started yet.",flush=True)
    if RUN_FULL_TRAINING:
        for role in ("reference","candidate"):
            run(continuation_command(RECOVERY,role))
        run(command("verify-pair","--mode","train","--archive",ARCHIVE))
        run(command("evaluate","--archive",ARCHIVE))
        run(command("verify-evaluation","--archive",ARCHIVE))
        # Keep the original verifier, and add a separate truthful proof receipt.
        shutil.copyfile(marker,DELIVERY_ROOT/"exact-continuation-proof.json")
        print("Full pairing and evaluation verified. Final delivery is next.",flush=True)
    else:
        print("Full training disabled; proof evidence retained in Drive.")
''')
# Preserve upstream final verification/download but avoid repackaging twice if possible.
put(9,'## 5. Download original evaluation diagnostics and keep the separate exact-continuation proof\n\nThe original packaging format records that its native checkpoint is not resumable. The private exact overlay proof and recovery manifests are separate from that unchanged native format. Do not publish weights, raw photos or full recovery payloads.\n')
# Cell 10 originally uses retain_delivery and files.download.
for c in nb['cells']:
 if c['cell_type']=='code':
  c['outputs']=[];c['execution_count']=None
  compile(''.join(c['source']),'<notebook>','exec')
nb['metadata'].pop('colab',None)
(root/'baomai_training_real_r139_resumable.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
print('Built and compiled all notebook code cells.')

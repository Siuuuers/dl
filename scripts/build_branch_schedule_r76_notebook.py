#!/usr/bin/env python3
"""Build the paired GPU branch-schedule notebook from an immutable source pin."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from build_inference_ablation_r53_notebooks import cell

SPARSE=['/scripts/','/docs/thesis/evidence/branch-schedule-r76/protocol.json','/data/reviews/fronts-2026-11-29-r73/']


def build(commit,driver_sha):
    if not re.fullmatch('[0-9a-f]{40}',commit) or not re.fullmatch('[0-9a-f]{64}',driver_sha):
        raise ValueError('Complete published source and driver identities required')
    cells=[cell('markdown','''
        # R76: train the branch that supplies our predictions

        **Choose a GPU runtime, then Run all.** This notebook tests one
        hypothesis with two matched training arms. No accuracy gain is assumed.

        Both arms begin from the supplied epoch-173 model and use the exact
        PR158 reviewed labels: 137 training photographs and 3,784 fronts.
        The native arm reduces the one-to-many training weight from 0.8 to 0.1.
        The candidate retains 0.8 throughout. The one-to-one weight is always
        the complement, so the two weights sum to one in each arm.

        Only the native criterion's final one-to-many weight changes. Both
        models retain native loss bodies, assignment rules, architecture,
        training images, seed, augmentations, optimizer and 30-epoch budget.
        Both are evaluated with the established one-to-many inference path.

        The pinned native head detaches the one-to-one branch's backbone input.
        The intervention therefore changes backbone/one-to-many optimization
        and the relative emphasis on the one-to-one head. Equal weight sums
        do not guarantee equal gradient magnitudes.
        '''),cell('markdown','''
        ## 1. Verify the fixed source

        To retain a run across sessions, set `BAOMAI_BRANCH_SCHEDULE_BASE` to an
        already mounted persistent folder before this cell. `BAOMAI_R61_CACHE`
        may reuse the verified assets of an earlier training notebook.
        Different or incomplete existing runs are preserved.
        '''),cell('code',f'''
        from pathlib import Path
        import hashlib, json, os, subprocess, sys
        SOURCE_COMMIT="{commit}"
        DRIVER_SHA256="{driver_sha}"
        BASE=Path(os.environ.get("BAOMAI_BRANCH_SCHEDULE_BASE","/content/baomai-branch-schedule-r76")).resolve()
        SOURCE,WORK=BASE/"source",BASE/"work"
        CACHE=Path(os.environ.get("BAOMAI_R61_CACHE","/content/baomai-r61-cache")).resolve()/"assets"
        for directory in (BASE,WORK,CACHE):directory.mkdir(parents=True,exist_ok=True)
        ENV={{**os.environ,"GIT_LFS_SKIP_SMUDGE":"1","GIT_TERMINAL_PROMPT":"0","PYTHONDONTWRITEBYTECODE":"1"}}
        def run(command,cwd=None):subprocess.run(list(map(str,command)),cwd=cwd,env=ENV,check=True)
        def git(*args):return subprocess.check_output(["git",*args],cwd=SOURCE,env=ENV,text=True).strip()
        if not (SOURCE/".git").exists():
            if SOURCE.exists() and any(SOURCE.iterdir()):raise RuntimeError("Existing source preserved; choose a fresh run directory.")
            run(["git","init",SOURCE]);run(["git","remote","add","origin","https://github.com/Siuuuers/dl.git"],SOURCE)
            run(["git","fetch","--depth=1","--filter=blob:none","origin",SOURCE_COMMIT],SOURCE)
            run(["git","sparse-checkout","init","--no-cone"],SOURCE)
            run(["git","sparse-checkout","set",*{SPARSE!r}],SOURCE)
            run(["git","checkout","--detach",SOURCE_COMMIT],SOURCE)
        if git("rev-parse","HEAD")!=SOURCE_COMMIT or git("status","--porcelain","--untracked-files=all"):
            raise RuntimeError("Changed source preserved; choose a fresh run directory.")
        SCRIPT=SOURCE/"scripts/run_branch_schedule_r76.py"
        assert hashlib.sha256(SCRIPT.read_bytes()).hexdigest()==DRIVER_SHA256
        def command(action,*extra):
            return [sys.executable,"-B",SCRIPT,action,"--root",SOURCE,"--work",WORK,"--cache-dir",CACHE,
                    "--source-commit",SOURCE_COMMIT,"--script-sha256",DRIVER_SHA256,*extra]
        print("Verified immutable source:",SOURCE_COMMIT)
        '''),cell('markdown','''
        ## 2. Prepare the exact shared inputs

        The frozen PR158 result archive supplies the precise reviewed training
        labels and unchanged trainer-validation labels. Image and initializer
        bytes are checked against their recorded hashes. R73 is the primary
        evaluation reference; the three historical references remain separate
        sensitivity comparisons on the same 20 development photographs.
        '''),cell('code','''
        from importlib.metadata import version
        import torch
        assert torch.cuda.is_available(),"Select a GPU runtime before running this training notebook."
        constraints=BASE/"torch-constraints.txt"
        constraints.write_text("".join(f"{name}=={version(name)}"+chr(10) for name in ("torch","torchvision")))
        run([sys.executable,"-m","pip","install","--quiet","-c",constraints,
             "ultralytics==8.4.182","opencv-python==5.0.0.93","numpy==2.4.6","Pillow==13.0.0","psutil"])
        run(command("prepare"))
        print(json.loads((WORK/"preflight.json").read_text())["budget_per_arm"])
        '''),cell('markdown','''
        ## 3. Check the treatment, then train the pair

        A small CPU guard verifies identical initial losses/gradients, the
        exact 30-epoch weight schedules, and finite final-epoch gradients.
        It makes no optimizer update. A separate four-batch GPU resource trial
        then checks the actual training setup; its weights are discarded.

        Each full arm starts afresh from the identical supplied initializer.
        It receives 4,110 image presentations, 1,050 batches and 78 expected
        optimizer updates, with seed 46, batch 4, 1280-pixel input and FP32 AdamW.
        Actual initialization, sampled image order, consumed augmented tensors,
        schedule weights and optimizer update indices are verified.

        The final epoch is evaluated in both arms. No evaluation score selects
        a checkpoint, seed or confidence threshold.
        '''),cell('code','''
        run([sys.executable,"-B",SOURCE/"scripts/check_branch_schedule_r76.py",
             "--root",SOURCE,"--work",WORK,"--output",WORK/"cpu-guard.json"])
        run(command("trial"))
        run(command("train","--arm","native_decay"))
        run(command("train","--arm","constant_many"))
        '''),cell('markdown','''
        ## 4. Evaluate, verify and download

        Compare missed fronts, all unmatched outputs, their duplicate subset,
        complete corner pairs within five/ten pixels, partial-front outcomes,
        invalid outputs and empty-scene outputs together. Both original-view
        and established two-view corner averaging results are retained.

        These are reused development photographs. A useful change here still
        needs confirmation on independent captures and a second training seed.
        No model is promoted automatically.

        Keep the full download. For GitHub return, extract only the outer upload
        ZIP and upload its result ZIP, return manifest and every wrapped model
        part together. Leave the model-part ZIPs wrapped.
        '''),cell('code','''
        run(command("evaluate"));run(command("verify"))
        summary=json.loads((WORK/"summary.json").read_text())
        print("Reference | arm | output | misses | extras | duplicates | pair5 | pair10")
        for reference,arms in summary["measurement"]["references"].items():
            for arm,outputs in arms.items():
                for output,scores in outputs.items():
                    d,p=scores["detection"],scores["pairs"]
                    print(reference,arm,output,d["fn"],d["fp"],d["duplicate_fp"],
                          f"{p['within5']}/{p['eligible']}",f"{p['within10']}/{p['eligible']}",sep=" | ")
        ARCHIVE=WORK/"baomai-branch-schedule-r76-upload.zip"
        from IPython.display import FileLink,display
        try:from google.colab import files
        except ImportError:display(FileLink(str(ARCHIVE)))
        else:files.download(str(ARCHIVE))
        ''')]
    for c in cells:
        if c['cell_type']=='code':compile(''.join(c['source']),'notebook-cell','exec')
    return {'cells':cells,'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python3','language':'python','name':'python3'},
      'language_info':{'name':'python'},'source_commit':commit,'driver_sha256':driver_sha,'experiment':'paired_branch_schedule_r76',
      'training':True,'automatic_promotion':False,'accelerator':'GPU'}}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-commit',required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();driver=hashlib.sha256(Path(__file__).with_name('run_branch_schedule_r76.py').read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(build(args.source_commit,driver),indent=1)+'\n')
    print(json.dumps({'path':str(args.output),'source_commit':args.source_commit,'driver_sha256':driver}))


if __name__=='__main__':main()

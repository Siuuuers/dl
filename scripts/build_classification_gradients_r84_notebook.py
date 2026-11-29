#!/usr/bin/env python3
"""Build four CPU Colab cells pinned to a published R84 source commit."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from build_inference_ablation_r53_notebooks import cell
import diagnose_classification_gradients_r84 as study


def build(commit,driver_sha,template=False):
    if not template and (not re.fullmatch("[0-9a-f]{40}",commit) or not re.fullmatch("[0-9a-f]{64}",driver_sha)):
        raise ValueError("Published source commit and driver SHA256 required")
    hashes=study.source_files(study.ROOT)
    sparse=["/scripts/",*["/"+n for n in hashes if not n.startswith("scripts/")]]
    cells=[cell("markdown", """
        # R84: understand the current models' confidence errors

        **Prepared diagnostic. Run all four cells in a CPU runtime. No GPU
        training is required.** The four current checkpoints each examine the
        same 137 training and 20 development photographs: exactly 628 full-model
        forwards. Both native branches are collected from each forward.

        The native targets, assignments and logits are recorded before a
        separate calculation compares native BCE, the existing QFL weighting,
        and one fixed varifocal-style weighting. Model parameters are frozen.
        This measures conditional score derivatives; it does not train or
        select a new model, change inference, or establish recognition gains.

        Keep training and development results separate. The development case
        anchors were selected from the independently verified R82 trace before
        this experiment. Their new unfused numerical values are compared with
        the old fused values rather than assumed identical.
        """),cell("markdown","""
        ## 1. Load the published source

        Optional: set `BAOMAI_CLASS_GRADIENT_BASE` to a persistent location and
        `BAOMAI_CLASS_GRADIENT_CACHE` to a verified R78/R81 cache. Source,
        results and cache must be separate directories. Existing changed
        source or partial results are preserved and cause a clear stop.
        """),cell("code",f'''
        from pathlib import Path
        import hashlib,json,os,re,subprocess,sys
        SOURCE_COMMIT="{commit}"
        DRIVER_SHA256="{driver_sha}"
        SOURCE_HASHES={hashes!r}
        if not re.fullmatch("[0-9a-f]{{40}}",SOURCE_COMMIT):
            raise RuntimeError("This authoring template awaits its published source pin. Use the final published notebook.")
        BASE=Path(os.environ.get("BAOMAI_CLASS_GRADIENT_BASE","/content/baomai-classification-gradients-r84")).resolve()
        SOURCE,WORK=BASE/"source",BASE/"work"
        CACHE=Path(os.environ.get("BAOMAI_CLASS_GRADIENT_CACHE",str(BASE/"cache"))).resolve()
        for directory in (BASE,WORK,CACHE): directory.mkdir(parents=True,exist_ok=True)
        ENV={{**os.environ,"GIT_LFS_SKIP_SMUDGE":"1","GIT_TERMINAL_PROMPT":"0","PYTHONDONTWRITEBYTECODE":"1","CUDA_VISIBLE_DEVICES":"","YOLO_CONFIG_DIR":str(WORK/"runtime-config")}}
        def run(command,cwd=None):subprocess.run(list(map(str,command)),cwd=cwd,env=ENV,check=True)
        def git(*args):return subprocess.check_output(["git",*args],cwd=SOURCE,env=ENV,text=True).strip()
        if not (SOURCE/".git").exists():
            if SOURCE.exists() and any(SOURCE.iterdir()):raise RuntimeError("Existing source preserved; choose a new base directory.")
            run(["git","init",SOURCE])
            run(["git","remote","add","origin","https://github.com/Siuuuers/dl.git"],SOURCE)
            run(["git","fetch","--depth=1","--filter=blob:none","origin",SOURCE_COMMIT],SOURCE)
            run(["git","sparse-checkout","init","--no-cone"],SOURCE)
            run(["git","sparse-checkout","set",*{sparse!r}],SOURCE)
            run(["git","checkout","--detach",SOURCE_COMMIT],SOURCE)
        def verify_source():
            if git("rev-parse","HEAD")!=SOURCE_COMMIT or git("status","--porcelain","--untracked-files=all"):
                raise RuntimeError("Different or changed source preserved; choose a fresh base directory.")
            for name,expected in SOURCE_HASHES.items():
                if hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()!=expected:raise RuntimeError("Pinned source differs: "+name)
        SCRIPT=SOURCE/"scripts/diagnose_classification_gradients_r84.py"
        def command(action):
            verify_source()
            return [sys.executable,"-B",SCRIPT,action,"--root",SOURCE,"--work",WORK,"--cache-dir",CACHE,"--source-commit",SOURCE_COMMIT,"--script-sha256",DRIVER_SHA256]
        verify_source()
        assert hashlib.sha256(SCRIPT.read_bytes()).hexdigest()==DRIVER_SHA256
        print("Verified published source:",SOURCE_COMMIT)
        '''),cell("markdown","""
        ## 2. Prepare and verify inputs without image inference

        Preserve the runtime's compatible Torch/torchvision pair. Pin the
        existing Ultralytics, NumPy, OpenCV and Pillow versions. The driver
        checks native source hashes, synthetic assignment/empty-image cases,
        analytic versus autograd derivatives, four checkpoint hashes, and all
        original photographs and labels. This cell makes no image forwards.
        """),cell("code",'''
        from importlib.metadata import version,PackageNotFoundError
        required={"ultralytics":"8.4.182","opencv-python":"5.0.0.93","numpy":"2.4.6","Pillow":"13.0.0"}
        def installed(name):
            try:return version(name)
            except PackageNotFoundError:return None
        if any(installed(n)!=v for n,v in required.items()):
            constraints=BASE/"torch-constraints.txt"
            constraints.write_text("".join(f"{n}=={version(n)}"+chr(10) for n in ("torch","torchvision")))
            run([sys.executable,"-m","pip","install","--quiet","-c",constraints,*[f"{n}=={v}" for n,v in required.items()]])
        run(command("prepare"))
        preflight=json.loads((WORK/"preflight.json").read_text())
        print("Prepared:",preflight["status"],"| image forwards:",preflight["image_forwards"],"| full run:",preflight["full_run_status"])
        '''),cell("markdown","""
        ## 3. Collect the frozen current-checkpoint observations

        This is the only cell that runs the 628 image forwards. No optimizer is
        created. Preserve every native target and assignment, and record both
        branches from each image. The subsequent calculation differentiates
        independent logit values only. No loss coefficients or thresholds are
        searched. A completed or partial run is preserved rather than replaced.
        """),cell("code",'''
        run(command("run"))
        summary=json.loads((WORK/"summary.json").read_text())
        print(summary["status"],"| forwards:",summary["image_forwards"],"| branch records:",summary["branch_images"],"| optimizer updates:",summary["optimizer_updates"])
        print("Foreground/target audit:",summary["foreground_q_audit"])
        '''),cell("markdown","""
        ## 4. Replay, inspect and download

        Replay every objective from saved logits and assignments without
        another model call. Keep the compact ZIP and all four raw NPZ files
        together for verification. They contain numeric diagnostics and no
        checkpoint weights. The four raw caches can occupy a few hundred MB.

        Upward and downward logit magnitudes describe local score pressure at
        fixed targets. They do not show parameter-gradient cancellation or a
        trained improvement. A weighting experiment remains a later decision.
        """),cell("code",'''
        run(command("verify"))
        summary=json.loads((WORK/"summary.json").read_text())
        verification=json.loads((WORK/"verification.json").read_text())
        print("Replay:",verification["status"],"| new forwards:",verification["new_image_forwards_in_replay"])
        for row in summary["groups"]:
            if row["split"]=="training" and row["branch"]=="one2many" and row["stratum"] in ("positive_q","unassigned") and row["direction"]=="all":
                print(row["checkpoint"],row["stratum"],{name:{key:value[key] for key in ("increase_score_mass","decrease_score_mass")} for name,value in row["objectives"].items()})
        ARTIFACTS=[WORK/"baomai-classification-gradients-r84-results.zip"]+[WORK/row["filename"] for row in summary["raw_files"].values()]
        from IPython.display import FileLink,display
        try:from google.colab import files
        except ImportError:
            for artifact in ARTIFACTS:display(FileLink(str(artifact)))
        else:
            for artifact in ARTIFACTS:files.download(str(artifact))
        ''')]
    for entry in cells:
        if entry["cell_type"]=="code":compile("".join(entry["source"]),"r84-notebook-cell","exec")
    return {"nbformat":4,"nbformat_minor":5,"cells":cells,"metadata":{"kernelspec":{"display_name":"Python3","language":"python","name":"python3"},"language_info":{"name":"python"},
            "experiment":"classification-gradients-r84","status":"prepared-awaiting-source-pin" if template else "prepared-not-executed","source_commit":commit,"driver_sha256":driver_sha,"code_cells":4,"image_forwards":628,"training":False}}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--source-commit");parser.add_argument("--output",type=Path,required=True);parser.add_argument("--template",action="store_true");args=parser.parse_args()
    driver=study.sha(study.ROOT/"scripts/diagnose_classification_gradients_r84.py")
    if not args.template:
        if not args.source_commit:raise ValueError("Published --source-commit is required")
        for path,expected in study.source_files(study.ROOT).items():
            payload=subprocess.check_output(["git","show",args.source_commit+":"+path],cwd=study.ROOT)
            if hashlib.sha256(payload).hexdigest()!=expected:raise ValueError("Published source differs: "+path)
    result=build("AWAITING_PUBLICATION" if args.template else args.source_commit,driver,args.template)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=1)+"\n")
    print(json.dumps({"path":str(args.output),"status":result["metadata"]["status"],"code_cells":4,"executed_image_forwards":0}))


if __name__=="__main__":main()

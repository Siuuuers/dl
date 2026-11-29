#!/usr/bin/env python3
"""Build the four-cell frozen native training-batch diagnostic notebook."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import textwrap

import analyze_training_batch_r92 as study


def cell(kind, text):
    value = {"cell_type": kind, "metadata": {}, "source": textwrap.dedent(text).strip().splitlines(keepends=True)}
    if value["source"]:
        value["source"][-1] = value["source"][-1].rstrip("\n") + "\n"
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


def build(commit, driver_sha, template=False):
    if not template and (not re.fullmatch(r"[0-9a-f]{40}", commit) or commit == "0"*40
                         or not re.fullmatch(r"[0-9a-f]{64}", driver_sha)):
        raise ValueError("Complete published source and driver hashes are required")
    hashes=study.source_files(study.ROOT)
    cells=[cell("markdown", """
        # Investigate background learning in the two cassette-detection heads

        **Select a GPU runtime, then run the four cells in order.** CPU is also
        supported but backward calculations can take longer. The notebook uses
        existing images and exact checkpoint downloads. It requires no uploads,
        account tokens, new photographs or manual annotations.

        The current QFL one-to-one recipe with IoU 0.50 suppression has a useful
        detection trade-off. This notebook investigates a training mechanism
        without changing that recognition program or training a new model.

        Compare three objectives on the same four native training-mode graphs:
        QFL, an equal BCE/QFL background mixture in both heads, and that mixture
        only in the one-to-one head. Native assignments, foreground terms and
        geometry losses remain fixed within each graph. Parameters never update.

        Misses, duplicates and other extras are our primary recognition outcomes.
        This diagnostic measures local gradients, so it produces no new recognition
        score and cannot guarantee that useful detections survive later training.
        """),cell("markdown", """
        ## 1. Verify the published source

        Keep source, work and cache directories separate. To reuse an already
        mounted persistent folder, set `BAOMAI_TRAINING_BATCH_BASE` before this
        cell. A different verified download cache can be supplied through
        `BAOMAI_TRAINING_BATCH_CACHE`. Changed sources or partial measurements
        are preserved, so use a fresh base for another experiment run.
        """),cell("code",f'''
        from pathlib import Path
        import hashlib,json,os,re,subprocess,sys
        sys.dont_write_bytecode=True
        SOURCE_COMMIT="{commit}"
        DRIVER_SHA256="{driver_sha}"
        SOURCE_HASHES={hashes!r}
        if not re.fullmatch("[0-9a-f]{{40}}",SOURCE_COMMIT) or SOURCE_COMMIT=="0"*40:
            raise RuntimeError("This authoring template has no published source pin. Open the final notebook.")
        BASE=Path(os.environ.get("BAOMAI_TRAINING_BATCH_BASE","/content/baomai-training-batch-r92")).resolve()
        SOURCE,WORK=BASE/"source",BASE/"work"
        CACHE=Path(os.environ.get("BAOMAI_TRAINING_BATCH_CACHE",str(BASE/"cache"))).resolve()
        for i,left in enumerate((SOURCE,WORK,CACHE)):
            for right in (SOURCE,WORK,CACHE)[i+1:]:
                if left==right or left in right.parents or right in left.parents:
                    raise RuntimeError("Source, work and cache must be separate and cannot nest.")
        for directory in (BASE,WORK,CACHE):directory.mkdir(parents=True,exist_ok=True)
        ENV={{**os.environ,"GIT_LFS_SKIP_SMUDGE":"1","GIT_TERMINAL_PROMPT":"0","PYTHONDONTWRITEBYTECODE":"1",
              "PYTHONHASHSEED":"46","CUBLAS_WORKSPACE_CONFIG":":4096:8","YOLO_CONFIG_DIR":str(WORK/"runtime-config")}}
        def run(command,cwd=None):
            subprocess.run(list(map(str,command)),cwd=cwd,env=ENV,check=True)
        def git(*args):
            return subprocess.check_output(["git",*args],cwd=SOURCE,env=ENV,text=True).strip()
        if not (SOURCE/".git").exists():
            if SOURCE.exists() and any(SOURCE.iterdir()):
                raise RuntimeError("Existing source preserved. Choose a fresh BAOMAI_TRAINING_BATCH_BASE.")
            run(["git","init",SOURCE])
            run(["git","remote","add","origin","https://github.com/Siuuuers/dl.git"],SOURCE)
            run(["git","fetch","--depth=1","--filter=blob:none","origin",SOURCE_COMMIT],SOURCE)
            run(["git","sparse-checkout","init","--no-cone"],SOURCE)
            run(["git","sparse-checkout","set","/scripts/"],SOURCE)
            run(["git","checkout","--detach",SOURCE_COMMIT],SOURCE)
        def verify_source():
            if git("rev-parse","HEAD")!=SOURCE_COMMIT or git("status","--porcelain","--untracked-files=all"):
                raise RuntimeError("Different or changed source preserved. Choose a fresh base.")
            for name,expected in SOURCE_HASHES.items():
                path=SOURCE/name
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                    raise RuntimeError("Pinned source differs: "+name)
        SCRIPT=SOURCE/"scripts/analyze_training_batch_r92.py"
        def command(action):
            verify_source()
            return [sys.executable,"-B",SCRIPT,action,"--root",SOURCE,"--work",WORK,"--cache-dir",CACHE,
                    "--source-commit",SOURCE_COMMIT,"--script-sha256",DRIVER_SHA256,"--device","auto"]
        verify_source()
        if hashlib.sha256(SCRIPT.read_bytes()).hexdigest()!=DRIVER_SHA256:
            raise RuntimeError("Pinned driver differs.")
        print("Verified source:",SOURCE_COMMIT)
        print("Results folder:",WORK)
        '''),cell("markdown", """
        ## 2. Prepare exact inputs and select the two batches

        Download the original 142-photo QFL training cohort, the supplied
        initializer and the returned QFL checkpoint. Thirteen source images are
        empty. The native loader uses the existing seed-46 recipe, batch size
        four, 1280-pixel input setting and zero workers.

        The selection is fixed before looking at model outputs: the first
        augmented mixed empty/nonempty batch containing a one-corner target,
        and the first nonempty-only batch containing such a target. Only one
        loader epoch is traversed. If either category is absent, the notebook
        records `selection_unavailable` and stops with zero model forwards.

        Exact consumed tensors are saved once for reuse across both checkpoints.
        Original and post-augmentation empty-image status are recorded separately.
        This cell checks source hashes, scalar identities and native assignment
        guards. It performs no model forward or parameter backward calculation.
        """),cell("code",'''
        from importlib.util import find_spec
        from importlib.metadata import version,PackageNotFoundError
        if find_spec("torch") is None or find_spec("torchvision") is None:
            run([sys.executable,"-m","pip","install","--quiet","--index-url",
                 "https://download.pytorch.org/whl/cpu","torch==2.10.0+cpu","torchvision==0.25.0+cpu"])
        required={"ultralytics":"8.4.182","opencv-python":"5.0.0.93","numpy":"2.4.6","Pillow":"13.0.0"}
        def installed(name):
            try:return version(name)
            except PackageNotFoundError:return None
        if any(installed(name)!=expected for name,expected in required.items()):
            constraints=BASE/"torch-constraints.txt"
            constraints.write_text("".join(f"{name}=={version(name)}"+chr(10) for name in ("torch","torchvision")))
            run([sys.executable,"-m","pip","install","--quiet","-c",constraints,
                 *[f"{name}=={expected}" for name,expected in required.items()]])
        run(command("prepare"))
        selection=json.loads((WORK/"selection.json").read_text())
        for kind,row in selection["selected"].items():
            print(kind,":",row["image_ids"],"| augmented fronts:",row["augmented_front_counts"])
        print("Inputs prepared. No model forwards or parameter updates yet.")
        '''),cell("markdown", """
        ## 3. Measure four frozen training-mode graphs

        Each checkpoint processes both selected batches once. Both native heads
        are retained. The declared branch weights are 0.8/0.2 for the initializer
        context and 0.1/0.9 for the returned-checkpoint context.

        Training mode preserves native BatchNorm and the one-to-one branch's
        detached feature route. Both mixtures reuse the same predictions and
        assignments. Foreground anchors with zero targets stay foreground.

        The diagnostic measures direct logit effects and eight parameter-gradient
        components per graph. Their stored Gram matrices provide objective norms,
        dot products and cosine similarities, including the one-to-one-only
        mixture without another forward or backward call. Temporary buffers and
        RNG are restored after gradient collection. No optimizer, EMA, scheduler
        or gradient-clipping step is performed.
        """),cell("code",'''
        run(command("run"))
        summary=json.loads((WORK/"summary.json").read_text())
        print("Status:",summary["status"],"| model forwards:",summary["model_forwards"],
              "| parameter-gradient calls:",summary["parameter_gradient_calls"],
              "| optimizer updates:",summary["optimizer_updates"])
        for graph in summary["graphs"]:
            print(graph["snapshot"],graph["batch_kind"])
            for name,row in graph["gradient_summary"]["all"]["objectives"].items():
                print(" ",name,"norm:",row["right_norm"],"cosine with QFL:",row["cosine"])
        print("These are local derivatives, not new recognition results.")
        '''),cell("markdown", """
        ## 4. Verify and download the complete return

        Replay the direct-logit equations independently with NumPy, verify
        unchanged foreground terms and replay every gradient summary from the
        saved per-parameter Gram matrices. No additional model call is made.

        The return includes exact selected input tensors, augmentation selection
        and RNG records, raw logits/targets/masks/owners/direct derivatives,
        gradient summaries, source identities and verification. It excludes
        checkpoint weights and the unselected image rasters.

        A small result downloads directly. A large result downloads as one
        outer ZIP containing ordered part ZIPs, a manifest and verification.
        If its name ends in `-upload.zip`, extract only that outer ZIP and return
        all wrapped part ZIPs plus both JSON files together. Leave each part ZIP
        wrapped. Keep the full download.

        Useful detections can also be assigned as background. A stronger local
        background penalty does not guarantee fewer unwanted outputs without
        recall loss. Global clipping in a future training run can change shared
        update scale even when an added one-to-one term has no direct shared
        feature gradient. The diagnostic reports that distinction and makes no
        training or default-selection decision automatically.
        """),cell("code",'''
        run(command("verify"))
        verification=json.loads((WORK/"verification.json").read_text())
        download=json.loads((WORK/"download.json").read_text())
        ARTIFACT=Path(download["download_path"])
        if not ARTIFACT.is_file():raise RuntimeError("Verified return is missing.")
        print("Verification:",verification["status"],"| result SHA256:",verification["archive_sha256"])
        print("Return format:",download["mode"],"| part ZIPs:",download["part_count"])
        from IPython.display import FileLink,display
        try:from google.colab import files
        except ImportError:display(FileLink(str(ARTIFACT)))
        else:files.download(str(ARTIFACT))
        ''')]
    for c in cells:
        if c["cell_type"]=="code":
            compile("".join(c["source"]),"r92-notebook-cell","exec")
    return {"nbformat":4,"nbformat_minor":5,"cells":cells,"metadata":{
        "kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python"},"experiment":"training-batch-r92",
        "status":"prepared-awaiting-source-pin" if template else "prepared-not-executed",
        "source_commit":commit,"driver_sha256":driver_sha,"code_cells":4,"planned_model_forwards":4,
        "planned_parameter_gradient_calls":32,"planned_logit_gradient_calls":16,"optimizer_updates":0,
        "objectives":list(study.OBJECTIVES),"training_result":False,"automatic_promotion":False}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--template",action="store_true")
    args=parser.parse_args()
    driver=study.sha(study.ROOT/"scripts/analyze_training_batch_r92.py")
    if not args.template:
        if not args.source_commit:raise ValueError("Published --source-commit is required")
        for name,expected in study.source_files().items():
            data=subprocess.check_output(["git","show",args.source_commit+":"+name],cwd=study.ROOT)
            if hashlib.sha256(data).hexdigest()!=expected:raise ValueError("Published source differs: "+name)
    notebook=build("AWAITING_PUBLICATION" if args.template else args.source_commit,driver,args.template)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(notebook,indent=1)+"\n")
    print(json.dumps({"path":str(args.output),"status":notebook["metadata"]["status"],
                      "source_commit":notebook["metadata"]["source_commit"],"source_files":len(study.source_files()),
                      "driver_sha256":driver,"code_cells":4,"executed_model_forwards":0}))


if __name__=="__main__":main()
